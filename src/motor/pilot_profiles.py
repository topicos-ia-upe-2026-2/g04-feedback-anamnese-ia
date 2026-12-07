"""Valida, congela e avalia o piloto brasileiro com perfis CMAS reproduzíveis."""
import argparse
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from motor.anamnese import (
    EXPLICIT_DURATION_CONTEXT,
    PRESENCE_CONTEXT,
    canonicalize_cmas_output,
    load_aliases,
    normalize_text,
)
from motor.cmas_profile import (
    CLASSIFICATION_BASELINE,
    VALIDATION,
    inference_options,
    load_profile,
    patient_boundary_model,
)
from motor.data import sha256
from motor.evaluate import act_set, prf, score_predictions
from motor.experiment_pt import candidate_extractor
from motor.model import pinned_model_path
from motor.pilot_pt import (
    CONFIG,
    acceptance,
    analysis_metrics,
    check_annotations,
    compare_spans,
    critical_report,
    evaluation_slot,
    freeze_annotations,
    load_classifier,
    load_frozen_classifier,
    predict_dialogues,
    predict_validation_checkpoint,
    protocol_hashes,
    read_json,
    read_segment_dialogues,
    run_spec,
    save_json,
    score_dialogues,
    test_identity,
    write_report,
)
from motor.segment_type import assert_segment_groups_disjoint, segment_groups

METRICS = {'concept_f1': 'slot_value_micro', 'attribute_f1': 'attribute_micro'}
PROTOCOL = 'perfis_cmas_v1'
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
MIN_ATTRIBUTE_GAIN = 0.05
MAX_CONCEPT_LOSS = 0.01


def resolve_comparison(args):
    files = {'candidato': (args.candidate_profile, 'candidate'),
             'bilingue_700': (args.baseline_profile, 'candidate'), 'lora04': (args.candidate_profile, 'lora04')}
    systems = {name: load_profile(path, system) for name, (path, system) in files.items()}
    shared = systems['candidato']
    shared_keys = (sha256(shared['type_model']), sha256(shared['aliases']), shared['canonicalize_values'])
    for system in systems.values():
        keys = (sha256(system['type_model']), sha256(system['aliases']), system['canonicalize_values'])
        if keys != shared_keys:
            raise ValueError('Os perfis precisam compartilhar classificador, dicionário e normalização')
    selection = {
        name: {**run_spec(profile['weights'], profile['type_model'], profile['context']),
               'profile_sha256': sha256(files[name][0]), 'profile_system': files[name][1],
               'canonicalize_values': profile['canonicalize_values']}
        for name, profile in systems.items()
    }
    for name, profile in systems.items():
        for asset in ('terminology', 'patient_boundary_model', 'training_groups'):
            if asset in profile:
                selection[name][f'{asset}_sha256'] = sha256(profile[asset])
        for option in ('patient_context', 'patient_boundary_policy', 'student_scope'):
            if option in profile:
                selection[name][option] = profile[option]
    protocol = protocol_hashes(args.config, shared['aliases'])
    for filename in ('pilot_profiles.py', 'cmas_profile.py', 'cmas_concept_grounding.py', 'cmas_coordination.py',
                     'patient_segmentation.py', 'patient_segmentation_context.py', 'student_request_scope.py'):
        protocol['source_sha256'][filename] = sha256(Path(__file__).with_name(filename))
    return systems, shared, selection, {**protocol, 'comparison': PROTOCOL}


def dialogue_counts(rows, predictions, aliases):
    counts = {metric: [] for metric in METRICS}
    for dialogue, prediction in zip(rows, predictions, strict=True):
        spans = list(compare_spans([dialogue], [prediction]))
        exact = analysis_metrics(spans, aliases)['cmas']['exact']
        for name, key in METRICS.items():
            score = exact[key] if exact else None
            counts[name].append(tuple(score[label] for label in ('tp', 'fp', 'fn')) if score else (0, 0, 0))
    return counts


def extraction_diagnostics(spans, *, aliases=None):
    aliases = aliases or {}
    counts = Counter()
    aligned_gold, aligned_predictions = [], []
    gold_questions = unexpected = 0
    gold_values = known_gold_values = 0
    label_counts = Counter()
    for _, expected, actual, _ in spans:
        gold, predicted = expected.get('acts', []), actual.get('atos_cmas')
        gold_items = act_set(gold, 'attribute')
        predicted_items = act_set(predicted or [], 'attribute')
        gold_values += len(gold)
        known_gold_values += sum((act['slot'], normalize_text(act['value']).casefold()) in aliases for act in gold)
        if 'acts' in expected:
            gold_questions += 1
            if actual.get('encaminhado_cmas'):
                aligned_gold.append(gold)
                aligned_predictions.append(predicted)
                gold_labels = Counter(item[2] for item in gold_items)
                predicted_labels = Counter(item[2] for item in predicted_items)
                label_counts.update(tp=sum((gold_labels & predicted_labels).values()),
                                    fp=sum((predicted_labels - gold_labels).values()),
                                    fn=sum((gold_labels - predicted_labels).values()))
        unexpected += bool(predicted) and not gold
        counts.update((item[2], 'tp') for item in gold_items & predicted_items)
        counts.update((item[2], 'fp') for item in predicted_items - gold_items)
        counts.update((item[2], 'fn') for item in gold_items - predicted_items)
    attributes = sorted({attribute for attribute, _ in counts})
    aligned = score_predictions(aligned_gold, aligned_predictions) if aligned_gold else None
    return {
        'attribute_counts': {name: prf(*(counts[name, key] for key in ('tp', 'fp', 'fn'))) for name in attributes},
        'missed_gold_questions': gold_questions - len(aligned_gold),
        'unexpected_clinical_outputs': unexpected,
        'v4_gold_coverage': {'supported': known_gold_values, 'total': gold_values},
        'aligned_attribute_labels': (prf(label_counts['tp'], label_counts['fp'], label_counts['fn'])
                                     if aligned_gold else None),
        'aligned_extraction': ({key: aligned[key] for key in ('n', 'invalid_outputs', *METRICS.values())}
                               if aligned else None),
    }


def promotion_report(systems, bootstrap, *, final):
    candidate = systems['candidato']
    baseline = systems['bilingue_700']
    comparison = bootstrap['bilingue_700']
    gain = comparison['attribute_f1']['delta']
    lower = comparison['attribute_f1']['intervalo_95'][0]
    concept = comparison['concept_f1']['delta']
    gate_fp = candidate['metrics']['gate']['fp'] - baseline['metrics']['gate']['fp']
    clinical_fp = (candidate['metrics']['diagnostics']['unexpected_clinical_outputs']
                   - baseline['metrics']['diagnostics']['unexpected_clinical_outputs'])
    checks = {
        'attribute_gain': {'value': gain, 'min': MIN_ATTRIBUTE_GAIN, 'passed': gain + 1e-12 >= MIN_ATTRIBUTE_GAIN},
        'attribute_interval_lower': {'value': lower, 'exclusive_min': 0, 'passed': lower > 0},
        'concept_delta': {'value': concept, 'min': -MAX_CONCEPT_LOSS, 'passed': concept + 1e-12 >= -MAX_CONCEPT_LOSS},
        'gate_false_positives_delta': {'value': gate_fp, 'max': 0, 'passed': gate_fp <= 0},
        'unexpected_clinical_outputs_delta': {'value': clinical_fp, 'max': 0, 'passed': clinical_fp <= 0},
        'pilot_targets': {'passed': all(check['passed'] for check in candidate['criteria'].values())},
    }
    return {'control': 'bilingue_700', 'checks': checks,
            'eligible': final and all(check['passed'] for check in checks.values())}


def paired_bootstrap(counts, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    candidate = counts['candidato']
    size = len(candidate['concept_f1'])
    if not size or draws < 2 or any(len(values) != size for scores in counts.values() for values in scores.values()):
        raise ValueError('A reamostragem exige os mesmos diálogos nos sistemas comparados')
    rng = random.Random(seed)
    samples = [rng.choices(range(size), k=size) for _ in range(draws)]

    def micro(values, indices):
        tp, fp, fn = map(sum, zip(*(values[index] for index in indices)))
        return prf(tp, fp, fn)['f1']

    def interval(left, right):
        deltas = [micro(left, sample) - micro(right, sample) for sample in samples]
        bands = quantiles(deltas, n=40, method='inclusive')
        return {'delta': micro(left, range(size)) - micro(right, range(size)),
                'intervalo_95': [bands[0], bands[-1]]}

    return {
        name: {metric: interval(candidate[metric], control[metric]) for metric in METRICS}
        for name, control in counts.items() if name != 'candidato'
    }


def prediction_runs(rows, classifier, systems, aliases, batch_size):
    model_path = pinned_model_path()
    options = {name: inference_options(profile, aliases) for name, profile in systems.items()}
    if batch_size:
        groups = defaultdict(dict)
        for name, profile in systems.items():
            groups[profile['weights']][name] = (classifier, profile['context'])
        for weights, settings in groups.items():
            predictions, timing = predict_validation_checkpoint(
                weights, settings, rows, model_path, batch_size, cmas_aliases=aliases, inference=options,
            )
            for name, output in predictions.items():
                if systems[name]['canonicalize_values']:
                    output = [canonicalize_cmas_output(dialogue, aliases) for dialogue in output]
                yield name, output, {'batch_inference': timing}
        return
    for name, profile in systems.items():
        weights = profile['weights']
        start = time.perf_counter()
        with candidate_extractor(weights.parent, weights.name, model_path) as extractor:
            load_seconds = time.perf_counter() - start
            predictions, seconds = predict_dialogues(
                rows, classifier, extractor, profile['context'], aliases=aliases,
                canonicalize=profile['canonicalize_values'], inference=options[name],
            )
        elapsed = list(seconds.values())
        timing = {'load_seconds': load_seconds, 'seconds_per_dialogue': seconds,
                  'mean_seconds_per_dialogue': sum(elapsed) / len(elapsed),
                  'p50_seconds_per_dialogue': median(elapsed),
                  'p95_seconds_per_dialogue': (quantiles(elapsed, n=20, method='inclusive')[-1]
                                               if len(elapsed) > 1 else elapsed[0])}
        yield name, predictions, timing


def compare_systems(rows, classifier, systems, aliases, targets, *, final, batch_size=None):
    critical = critical_report(classifier)
    reports, counts = {}, {}
    for name, predictions, timing in prediction_runs(rows, classifier, systems, aliases, batch_size):
        metrics = score_dialogues(rows, predictions, aliases)
        metrics['diagnostics'] = extraction_diagnostics(compare_spans(rows, predictions), aliases=aliases)
        metrics.update(timing)
        counts[name] = dialogue_counts(rows, predictions, aliases)
        inference = inference_options(systems[name], aliases)
        checks = critical_report(classifier, inference=inference) if inference else critical
        criteria = acceptance(metrics, checks, targets)
        reports[name] = {'metrics': metrics, 'criteria': criteria}
        if inference:
            reports[name]['critical'] = checks
        if final:
            reports[name]['decision'] = ('piloto' if all(check['passed'] for check in criteria.values())
                                         else 'revisao_assistida')
        print(f'Comparação concluída: {name}', flush=True)
    bootstrap = paired_bootstrap(counts)
    promotion = promotion_report(reports, bootstrap, final=final)
    if final:
        reports['candidato']['decision'] = 'piloto' if promotion['eligible'] else 'revisao_assistida'
    return {'critical': critical, 'systems': reports, 'paired_bootstrap': bootstrap,
            'promotion': promotion,
            'bootstrap_draws': BOOTSTRAP_DRAWS, 'bootstrap_seed': BOOTSTRAP_SEED}


def validate_profiles(args):
    systems, shared, selection, protocol = resolve_comparison(args)
    rows = read_segment_dialogues(args.validation, allow_inconclusive=True)
    questions = check_annotations(rows)
    for training in profile_training_groups(systems):
        assert_segment_groups_disjoint(training, segment_groups(rows))
    classifier = load_classifier(shared['type_model'], rows)
    ablation_path = getattr(args, 'ablation_profile', None)
    if ablation_path:
        ablation = load_profile(ablation_path)
        if (sha256(ablation['type_model']) != sha256(shared['type_model'])
                or sha256(ablation['aliases']) != sha256(shared['aliases'])
                or ablation['canonicalize_values'] != shared['canonicalize_values']
                or any(ablation.get(key) != shared.get(key)
                       for key in ('patient_context', 'terminology', 'patient_boundary_model',
                                   'patient_boundary_policy', 'student_scope'))):
            raise ValueError('A ablação precisa compartilhar classificador, dicionário e normalização')
        ablation_spec = run_spec(ablation['weights'], ablation['type_model'], ablation['context'])
        if (ablation_spec['adapter_hashes'] != selection['candidato']['adapter_hashes']
                or (shared['context'], ablation['context']) != (EXPLICIT_DURATION_CONTEXT, PRESENCE_CONTEXT)):
            raise ValueError('A ablação deve conservar o adaptador e variar somente a regra de duração')
        systems['sem_regra_duracao'] = ablation
    batch_size = getattr(args, 'batch_size', None)
    if batch_size is not None and batch_size < 1:
        raise ValueError('O tamanho de lote precisa ser positivo')
    results = compare_systems(rows, classifier, systems, load_aliases(shared['aliases']),
                              read_json(args.config)['targets'], final=False, batch_size=batch_size)
    if ablation_path:
        results['ablation'] = {'profile_sha256': sha256(ablation_path), 'spec': ablation_spec,
                               'system': results['systems'].pop('sem_regra_duracao')}
    return {'phase': 'validacao', 'protocol': protocol, 'selection': selection, 'batch_size': batch_size,
            'validation_sha256': sha256(args.validation), 'dialogues': len(rows), 'gold_questions': questions,
            **results}


def check_report(report, protocol, selection):
    systems = report.get('systems', {})
    required = {'gate', 'cmas', 'macro_f1', 'coverage', 'diagnostics'}
    if (report.get('phase') != 'validacao' or report.get('protocol') != protocol
            or report.get('selection') != selection or not isinstance(systems, dict)
            or set(systems) != set(selection)
            or any(not isinstance(row, dict) or not isinstance(row.get('metrics'), dict)
                   or not required <= row['metrics'].keys() or not row.get('criteria') for row in systems.values())
            or report.get('promotion', {}).get('eligible') is not False):
        raise ValueError('A validação registrada precisa corresponder aos perfis e à implementação atuais')


def profile_training_groups(systems):
    groups = []
    for profile in systems.values():
        if profile.get('patient_boundary_model'):
            groups.append(patient_boundary_model(profile).provenance['fitted_groups'])
        if profile.get('training_groups'):
            groups.append(read_json(profile['training_groups']))
    return groups


def freeze_profiles(args):
    systems, shared, selection, protocol = resolve_comparison(args)
    report = read_json(args.validation_report)
    check_report(report, protocol, selection)
    freeze_annotations(args, report, protocol, (shared['type_model'],), shared['aliases'],
                       additional_training_groups=profile_training_groups(systems))


def evaluate_profiles(args):
    systems, shared, selection, protocol = resolve_comparison(args)
    report = read_json(args.validation_report)
    check_report(report, protocol, selection)
    reference = args.frozen / 'reference.json'
    manifest_path = args.frozen / 'manifest.json'
    output = args.frozen / 'results.json'
    manifest = read_json(manifest_path)
    if (manifest['protocol'] != protocol or manifest['selection'] != selection
            or manifest['validation_report_sha256'] != sha256(args.validation_report)
            or manifest['reference_sha256'] != sha256(reference)):
        raise ValueError('A referência, a implementação ou os perfis congelados mudaram')
    rows = read_json(reference)
    identity = test_identity(rows)
    if manifest['test_identity'] != identity:
        raise ValueError('A transcrição congelada mudou')
    with evaluation_slot(rows, output) as registry:
        classifier = load_frozen_classifier(shared['type_model'], rows)
        results = compare_systems(rows, classifier, systems, load_aliases(shared['aliases']),
                                  read_json(args.config)['targets'], final=True)
        result = {'phase': 'teste_cego', 'manifest_sha256': sha256(manifest_path), **results}
        save_json(registry, result)
        save_json(output, result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('--report', type=Path, required=True)
    validate.add_argument('--ablation-profile', type=Path)
    validate.add_argument('--batch-size', type=int, help='Inferência em lotes na validação de desenvolvimento')
    freeze = commands.add_parser('freeze')
    for name in ('packet', 'first', 'second', 'reconciled', 'alias-review', 'output'):
        freeze.add_argument('--' + name, type=Path, required=True)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--frozen', type=Path, required=True)
    for command in (validate, freeze, evaluate):
        command.add_argument('--candidate-profile', type=Path, required=True)
        command.add_argument('--baseline-profile', type=Path, default=CLASSIFICATION_BASELINE)
        command.add_argument('--config', type=Path, default=CONFIG)
    for command in (validate, freeze):
        command.add_argument('--validation', type=Path, default=VALIDATION)
    for command in (freeze, evaluate):
        command.add_argument('--validation-report', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'validate':
            if args.report.exists():
                raise ValueError('Use um novo caminho para o relatório de validação')
            write_report(args.report, validate_profiles(args))
        elif args.command == 'freeze':
            freeze_profiles(args)
        else:
            evaluate_profiles(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
