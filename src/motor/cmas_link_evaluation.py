"""Select an R9 checkpoint and confirm the frozen candidate only on reserved references."""
import argparse
import fcntl
import gc
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from hashlib import sha256 as digest
from pathlib import Path

from motor import pilot_profiles, pilot_pt
from motor.anamnese import canonicalize_cmas_output, load_aliases
from motor.cmas_link_training import (
    DATA,
    EXAMPLES,
    HISTORICAL,
    LOSS_FILE,
    RECIPE,
    SELECTION,
    TRAIN_FILE,
    audit_errors,
    question_key,
)
from motor.cmas_profile import CLASSIFICATION_BASELINE, inference_options, load_profile
from motor.cmas_refinement_context import retry_invalid
from motor.cmas_refinement_evaluation import bounded_generate
from motor.data import CODE_ROOT, sha256
from motor.evaluate import act_set
from motor.experiment_pt import (
    adapter_hashes,
    candidate_extractor,
    data_file,
    validate_rows,
    write_once,
)
from motor.model import pinned_model_path
from motor.pilot_pt import read_json, read_segment_dialogues, save_json
from motor.prepare_pt import save_jsonl
from motor.segment_type import (
    assert_segment_groups_disjoint,
    segment_groups,
    validate_disjoint,
)

ARTIFACTS = Path('artifacts/cmas-otimizacao-r9')
REGRESSION = EXAMPLES / 'regressao_vinculo_r9.jsonl'
R5 = CODE_ROOT / 'configs/cmas_candidato_escopo_r5.json'
FROZEN_R8 = Path('artifacts/cmas-otimizacao-r8/predicoes_r8_candidato.json')
REGISTRATION_R8 = FROZEN_R8.with_name('registro_r8.json')
BLIND_REGISTRATION = CODE_ROOT.parent / 'data/revisao-classificacao-piloto/confirmacao-r2/manifesto-entrega.json'
STEPS = (150, 300)
BATCH_SIZE = 4
CONTROL_OPTIONS = {'scoped_cmas': True}
SOURCE_FILES = (
    'anamnese.py', 'cmas_administrative_scope.py', 'cmas_concept_grounding.py', 'cmas_coordination.py',
    'cmas_link_evaluation.py', 'cmas_link_training.py', 'cmas_profile.py', 'cmas_refinement_attributes.py', 'cmas_refinement_context.py',
    'cmas_refinement_evaluation.py', 'cmas_refinement_grounding.py', 'cmas_refinement_scope.py', 'model.py',
    'patient_segmentation.py', 'patient_segmentation_context.py', 'pilot_profiles.py', 'pilot_pt.py',
    'prepare_pt.py', 'segments.py', 'student_request_scope.py', 'turn_type.py',
)


def checkpoint_rank(name, report):
    exact = report['metrics']['cmas']['exact']
    step = int(name.split('_', 1)[0])
    return (-exact['attribute_micro']['f1'], -exact['slot_value_micro']['f1'], step, not name.endswith('_guard'))


def choose_checkpoint(systems):
    baseline = systems['r8']['metrics']
    exact = baseline['cmas']['exact']
    checks = {}
    for name, report in systems.items():
        if name == 'r8':
            continue
        metrics = report['metrics']
        candidate = metrics['cmas']['exact']
        checks[name] = {
            'concept_gain': candidate['slot_value_micro']['f1'] > exact['slot_value_micro']['f1'],
            'link_gain': candidate['attribute_micro']['f1'] > exact['attribute_micro']['f1'],
            'regression_thresholds': all(check['passed'] for key, check in report['criteria'].items()
                                         if key not in ('concept_f1', 'attribute_f1')),
            'routing_false_positives': metrics['gate']['fp'] <= baseline['gate']['fp'],
            'clinical_false_positives': (
                metrics['diagnostics']['unexpected_clinical_outputs'] <=
                baseline['diagnostics']['unexpected_clinical_outputs']
                and metrics['unwarranted_acts'] <= baseline['unwarranted_acts']
            ),
        }
    eligible = [name for name, values in checks.items() if all(values.values())]
    return min(eligible, key=lambda name: checkpoint_rank(name, systems[name]), default=None), checks


def canonical_reference(rows, aliases):
    canonical = deepcopy(rows)
    for dialogue in canonical:
        for turn in dialogue['turns']:
            for span in turn['trechos']:
                if 'acts' in span:
                    span['acts'] = pilot_pt.equivalent_acts(span['acts'], aliases)
    return canonical


def score(rows, predictions, classifier, profile, aliases):
    metrics = pilot_pt.score_dialogues(rows, predictions, aliases)
    spans = list(pilot_pt.compare_spans(rows, predictions))
    metrics['diagnostics'] = pilot_profiles.extraction_diagnostics(spans, aliases=aliases)
    metrics['unwarranted_acts'] = sum(len(actual.get('atos_cmas') or []) for _, gold, actual, _ in spans
                                     if not gold.get('acts'))
    multi = [(gold['acts'], actual.get('atos_cmas')) for _, gold, actual, _ in spans
             if len(act_set(gold.get('acts', []), 'slot_value')) > 1]
    distinct = [(gold, actual) for gold, actual in multi
                if len({frozenset(a['attributes']) for a in gold}) > 1]

    def exact_questions(items):
        return {'exact_questions': sum(p is not None and act_set(g) == act_set(p) for g, p in items),
                'gold_questions': len(items)}

    metrics.update(multi_concept=exact_questions(multi), distinct_attributes=exact_questions(distinct))
    critical = pilot_pt.critical_report(classifier, inference=inference_options(profile, aliases))
    targets = read_json(pilot_pt.CONFIG)['targets']
    return {'metrics': metrics, 'critical': critical, 'criteria': pilot_pt.acceptance(metrics, critical, targets)}


def training_inputs():
    manifest = read_json(DATA / 'manifest.json')
    receipt_path = ARTIFACTS / 'balanced_pt' / 'training.json'
    receipt = read_json(receipt_path)
    if (receipt['iterations_completed'] != STEPS[-1] or receipt['exit_code'] != 0
            or receipt['examples_seen'] != 600 or receipt['data_manifest_sha256'] != sha256(DATA / 'manifest.json')
            or receipt['recipe_sha256'] != sha256(RECIPE)):
        raise ValueError('O ajuste R9 deve ter concluído os 300 passos com os insumos registrados')
    return manifest, receipt_path


def shared_protocol():
    base = load_profile(R5)
    control = load_profile(CLASSIFICATION_BASELINE)
    keys = ('type_model', 'aliases', 'canonicalize_values')
    if any(base[key] != control[key] for key in keys) or not base['canonicalize_values']:
        raise ValueError('O R5 e o passo 700 devem compartilhar o limiar e o dicionário v4')
    protocol = pilot_pt.protocol_hashes(pilot_pt.CONFIG, base['aliases'])
    protocol['source_sha256'].update({name: sha256(Path(__file__).with_name(name)) for name in SOURCE_FILES})
    blind = read_json(BLIND_REGISTRATION)
    protocol.update(blind_packet_sha256=blind['packet_sha256'], blind_test_identity=blind['test_identity'],
                    regression_reference_sha256=sha256(REGRESSION))
    protocol.update(r5_profile_sha256=sha256(R5), step700_profile_sha256=sha256(CLASSIFICATION_BASELINE),
                    r8_registration_sha256=sha256(REGISTRATION_R8), batch_size=BATCH_SIZE)
    return base, control, protocol


def profile_for_checkpoint(name, base):
    step = int(name.split('_', 1)[0])
    weights = (ARTIFACTS / 'balanced_pt' / 'adapters' / f'{step:07}_adapters.safetensors').resolve()
    return {**base, **CONTROL_OPTIONS, 'weights': weights, 'room_organization_guard': name.endswith('_guard')}


def profile_document(profile, training_groups):
    document = read_json(R5)
    spec = document['systems']['candidate']
    weights = profile['weights']
    spec.update(weights=str(weights.relative_to(CODE_ROOT)), adapter_hashes=adapter_hashes(weights.parent, weights.name),
                scoped_cmas=True, room_organization_guard=profile['room_organization_guard'],
                training_groups={'path': str(training_groups.resolve().relative_to(CODE_ROOT)),
                                 'sha256': sha256(training_groups)})
    return document


def include_training_groups(base, manifest):
    original = read_json(base['training_groups'])
    selection = data_file(DATA, manifest, SELECTION)
    reserved = read_segment_dialogues(selection, allow_inconclusive=True)
    train = validate_rows(data_file(DATA, manifest, TRAIN_FILE))
    loss = validate_rows(data_file(DATA, manifest, LOSS_FILE))
    partition = segment_groups(reserved)
    ids = {r['dialogue_id'] for r in train + loss}
    used = [d for n in (6, 7, 8) for d in read_segment_dialogues(
        EXAMPLES / f'valid_contexto_r{n}.jsonl', allow_inconclusive=True) if d['dialogue_id'] in ids]
    native = segment_groups(used)
    groups = {'ids': sorted(ids | set(original['ids'])),
              'digests': sorted(set(native['digests']) | set(original['digests'])),
              'contrast_groups': sorted({r['group_id'] for r in train + loss} | set(original.get('contrast_groups', ())))}
    assert_segment_groups_disjoint(groups, partition)
    return groups


def generate_r8(backend, messages, tokens, size, *, receipt):
    answers, attempted, accepted = retry_invalid(bounded_generate, backend, messages, tokens, size)
    receipt.update(attempts=attempted, valid_after_retry=accepted)
    return answers


def generate_predictions(rows, classifier, settings, aliases, *, r8_retry=False):
    import mlx.core as mx

    names = defaultdict(dict)
    output, inference_info = {}, {}
    model = pinned_model_path()
    mx.set_cache_limit(256 * 1024 * 1024)
    for name, profile in settings.items():
        names[profile['weights']][name] = profile
    for weights, profiles in names.items():
        retry = {}

        generate = partial(generate_r8, receipt=retry) if r8_retry and 'r8' in profiles else bounded_generate
        predictions, timings = pilot_pt.predict_validation_checkpoint(
            weights, {name: (classifier, profile['context']) for name, profile in profiles.items()},
            rows, model, BATCH_SIZE, cmas_aliases=aliases,
            inference={name: inference_options(profile, aliases) for name, profile in profiles.items()},
            batch_generator=generate,
        )
        for name, values in predictions.items():
            output[name] = [canonicalize_cmas_output(d, aliases) for d in values]
            inference_info[name] = {'batch': timings, 'r8_schema_retry': retry}
        gc.collect()
        mx.clear_cache()
    return output, inference_info


def recorded_r8(rows):
    evidence = read_json(HISTORICAL)['r8']
    full_result = Path(evidence['full_result']['path_from_src'])
    result = read_json(full_result)
    saved = read_json(FROZEN_R8)
    if (sha256(full_result) != evidence['full_result']['sha256'] or
            sha256(FROZEN_R8) != result['systems']['candidato']['prediction_sha256'] or
            saved['identity']['registration_sha256'] != sha256(REGISTRATION_R8)):
        raise ValueError('As predições congeladas do R8 não correspondem ao relatório registrado')
    by_id = {row['dialogue_id']: row for row in saved['predictions']}
    return [by_id[row['dialogue_id']] for row in rows]


def select():
    destination = ARTIFACTS / 'selecao.json'
    if destination.exists():
        raise FileExistsError(destination)
    manifest, receipt = training_inputs()
    base, _, protocol = shared_protocol()
    path = data_file(DATA, manifest, SELECTION)
    source = read_segment_dialogues(path, allow_inconclusive=True)
    questions = pilot_pt.check_annotations(source)
    groups = include_training_groups(base, manifest)
    aliases = load_aliases(base['aliases'])
    rows = canonical_reference(source, aliases)
    classifier = pilot_pt.load_frozen_classifier(base['type_model'], rows)
    if classifier.threshold != .28:
        raise ValueError('Limiar divergente do controle 0,28')
    names = [name for step in STEPS for name in (str(step), f'{step}_guard')]
    profiles = {name: profile_for_checkpoint(name, base) for name in names}
    regression = canonical_reference(read_segment_dialogues(REGRESSION), aliases)
    validate_disjoint(rows, regression)
    assert_segment_groups_disjoint(groups, segment_groups(regression))
    all_predictions, inference_info = generate_predictions([*rows, *regression], classifier, profiles, aliases)
    predictions = {name: output[:len(rows)] for name, output in all_predictions.items()}
    fixtures = {name: list(pilot_pt.compare_spans(regression, output[len(rows):]))
                for name, output in all_predictions.items()}
    guard_ablation = {}
    for step in (str(i) for i in STEPS):
        without, with_guard = fixtures[step], fixtures[f'{step}_guard']
        adjusted = [(gold, a, b) for (_, gold, a, _), (_, _, b, _) in zip(without, with_guard, strict=True)
                    if a.get('atos_cmas') != b.get('atos_cmas')]
        guard_ablation[step] = {
            'admin_acts_without_guard': sum(len(a.get('atos_cmas') or []) for _, g, a, _ in without if not g.get('acts')),
            'admin_acts_with_guard': sum(len(a.get('atos_cmas') or []) for _, g, a, _ in with_guard if not g.get('acts')),
            'clinical_spans_changed': sum(bool(g.get('acts')) for g, _, _ in adjusted),
            'gate_unchanged': all(a.get('encaminhado_cmas') == b.get('encaminhado_cmas')
                                  for (_, _, a, _), (_, _, b, _) in zip(without, with_guard, strict=True)),
        }
    baselines = recorded_r8(rows)
    systems = {'r8': score(rows, baselines, classifier, base, aliases)}
    systems.update({name: score(rows, predictions[name], classifier, profile, aliases)
                    for name, profile in profiles.items()})
    for step, ablation in guard_ablation.items():
        systems[f'{step}_guard']['criteria']['guard_regression'] = {
            'passed': ablation['gate_unchanged'] and ablation['clinical_spans_changed'] == 0,
        }
    picked, checks = choose_checkpoint(systems)
    while picked:
        # The two options use the same extractor. If the preferred option fails
        # the runtime check, continue with the next eligible option.
        consistency = agreement(rows, all_predictions[picked], classifier, profiles[picked], aliases,
                                extra=(regression[0], regression[-1]))
        systems[picked]['criteria']['individual_batch_agreement'] = consistency
        if consistency['passed']:
            break
        picked, checks = choose_checkpoint(systems)
    picked, checks = choose_checkpoint(systems)
    artifacts = {'predictions': ARTIFACTS / 'predicoes_selecao.json', 'groups': ARTIFACTS / 'grupos_treino.json'}
    save_json(artifacts['predictions'], predictions)
    save_json(artifacts['groups'], groups)
    profile_path = ARTIFACTS / 'perfil_candidato.json'
    if picked:
        save_json(profile_path, profile_document(profiles[picked], artifacts['groups']))
    save_json(destination, {
        'phase': 'selecao_desenvolvimento', 'independent_human_reference': False,
        'dialogues': len(rows), 'questions': questions, 'selected': picked, 'checks': checks,
        'protocol': protocol, 'data_manifest_sha256': sha256(DATA / 'manifest.json'),
        'training_receipt_sha256': sha256(receipt), 'validation_sha256': sha256(path),
        'profile_sha256': sha256(profile_path) if picked else None, 'r8_predictions_sha256': sha256(FROZEN_R8),
        'predictions_sha256': sha256(artifacts['predictions']), 'systems': systems, 'inference': inference_info,
        'organization_ablation_fixtures': guard_ablation,
        'checkpoints': {n: adapter_hashes(p['weights'].parent, p['weights'].name)
                        for n, p in profiles.items() if not n.endswith('_guard')},
    })
    print(f'Seleção de desenvolvimento: {picked or "nenhum checkpoint elegível"}', flush=True)


def frozen_profiles():
    path = ARTIFACTS / 'selecao.json'
    result = read_json(path)
    base, step700, protocol = shared_protocol()
    profile = ARTIFACTS / 'perfil_candidato.json'
    if (not result['selected'] or result['profile_sha256'] != sha256(profile) or result['protocol'] != protocol
            or result['data_manifest_sha256'] != sha256(DATA / 'manifest.json')):
        raise ValueError('A validação inédita exige um candidato selecionado e os insumos íntegros')
    systems = {'candidato': load_profile(profile), 'r8': {**base, **CONTROL_OPTIONS}, 'bilingue_700': step700}
    return systems, {
        'protocol': protocol, 'selection_report_sha256': sha256(path), 'profile_sha256': sha256(profile),
        'data_manifest_sha256': sha256(DATA / 'manifest.json'),
    }


def freeze(paths):
    _, identity = frozen_profiles()
    entries = [{'name': path.name, 'sha256': sha256(path)} for path in paths]
    if len({entry['name'] for entry in entries}) != len(entries):
        raise ValueError('As referências reservadas precisam de nomes distintos')
    write_once(ARTIFACTS / 'registro_validacao.json', {**identity, 'references': entries})


def reference_fingerprints(rows):
    queries = {question_key(t['text'][s['inicio']:s['fim']]) for d in rows for t in d['turns']
               for s in t['trechos'] if 'acts' in s}
    return {'groups': segment_groups(rows), 'question_sha256': sorted(
        digest(key.encode('utf-8')).hexdigest() for key in queries if len(key.split()) >= 4)}


def check_separation(rows, systems):
    historical = [read_segment_dialogues(EXAMPLES / f'valid_contexto_r{n}.jsonl', allow_inconclusive=True)
                  for n in (6, 7, 8)]
    validate_disjoint(*historical, rows)
    groups = segment_groups(rows)
    for training in pilot_profiles.profile_training_groups(systems):
        assert_segment_groups_disjoint(training, groups)
    manifest = read_json(DATA / 'manifest.json')
    prior = [t['text'][s['inicio']:s['fim']] for batch in historical for d in batch for t in d['turns']
             for s in t['trechos'] if 'acts' in s]
    for name in (TRAIN_FILE, LOSS_FILE):
        prior.extend(r['text'] for r in validate_rows(data_file(DATA, manifest, name)))
    seen = {question_key(text) for text in prior}
    overlaps = [(d['dialogue_id'], t['id'], s['inicio'], s['fim']) for d in rows for t in d['turns']
                for s in t['trechos'] if 'acts' in s
                and (key := question_key(t['text'][s['inicio']:s['fim']])) in seen and len(key.split()) >= 4]
    if overlaps:
        raise ValueError(f'Perguntas repetidas na referência reservada: {overlaps}')


def compare(rows, systems, *, require_agreement=False, audit_path=None):
    questions = pilot_pt.check_annotations(rows)
    if len(rows) < pilot_pt.MIN_DIALOGUES or questions < pilot_pt.MIN_QUESTIONS:
        raise ValueError('A referência precisa de ao menos 24 diálogos e 100 perguntas')
    check_separation(rows, systems)
    profile = systems['candidato']
    classifier = pilot_pt.load_frozen_classifier(profile['type_model'], rows)
    aliases = load_aliases(profile['aliases'])
    rows = canonical_reference(rows, aliases)
    predictions, timings = generate_predictions(rows, classifier, systems, aliases, r8_retry=True)
    reports = {name: score(rows, output, classifier, systems[name], aliases) for name, output in predictions.items()}
    counts = {name: pilot_profiles.dialogue_counts(rows, output, aliases) for name, output in predictions.items()}
    bootstrap = pilot_profiles.paired_bootstrap(counts)
    promotion = pilot_profiles.promotion_report(reports, bootstrap, final=True)
    delta = reports['candidato']['metrics']['unwarranted_acts'] - reports['bilingue_700']['metrics']['unwarranted_acts']
    promotion['checks']['unwarranted_act_delta'] = {'value': delta, 'max': 0, 'passed': delta <= 0}
    if require_agreement:
        promotion['checks']['individual_batch_agreement'] = agreement(rows, predictions['candidato'], classifier,
                                                                      profile, aliases)
    promotion['eligible'] = all(check['passed'] for check in promotion['checks'].values())
    audit = list(audit_errors(rows, predictions['candidato'], aliases))
    diagnostics = {'spans': len(audit), 'preliminary_classes': dict(Counter(
        label for row in audit for label in row['classificacao_preliminar']))}
    if audit_path is not None:
        save_jsonl(audit_path, audit)
        diagnostics['sha256'] = sha256(audit_path)
    return {'dialogues': len(rows), 'questions': questions, 'systems': reports, 'inference': timings,
            'paired_bootstrap': bootstrap, 'promotion': promotion, 'candidate_audit': diagnostics}


def agreement(rows, batched, classifier, profile, aliases, *, extra=()):
    # Fixed sample plus the explicit organization and coordinated-request fixtures when selecting.
    sample = [*rows[::max(1, len(rows) // 3)][:3], *extra]
    expected = {row['dialogue_id']: row for row in batched}
    weights = profile['weights']
    with candidate_extractor(weights.parent, weights.name, pinned_model_path()) as backend:
        actual, _ = pilot_pt.predict_dialogues(
            sample, classifier, backend, profile['context'], aliases=aliases,
            canonicalize=True, inference=inference_options(profile, aliases))
    disagreements = [row['dialogue_id'] for row in actual if row != expected[row['dialogue_id']]]
    return {'dialogues': len(actual), 'disagreements': disagreements, 'passed': not disagreements}


def validate(paths):
    output = ARTIFACTS / 'validacao_inedita.json'
    if output.exists():
        raise FileExistsError(output)
    systems, identity = frozen_profiles()
    registry = ARTIFACTS / 'registro_validacao.json'
    registration = read_json(registry)
    entries = [{'name': path.name, 'sha256': sha256(path)} for path in paths]
    if registration != {**identity, 'references': entries}:
        raise ValueError('Os perfis ou a referência inédita diferem do registro congelado')
    partitions = [read_segment_dialogues(path, allow_inconclusive=True) for path in paths]
    validate_disjoint(*partitions)
    rows = [row for partition in partitions for row in partition]
    if any(row.get('synthetic') is not True or row.get('independent_human') is not False for row in rows):
        raise ValueError('Esta etapa é exclusiva para diálogos sintéticos de desenvolvimento')
    result = compare(rows, systems, require_agreement=True,
                     audit_path=ARTIFACTS / 'auditoria_validacao_inedita.jsonl')
    save_json(output, {'phase': 'validacao_sintetica_inedita', 'independent_human_reference': False,
                        'registration_sha256': sha256(registry),
                        'reference_fingerprints': reference_fingerprints(rows), **result})


def blind_identity():
    systems, identity = frozen_profiles()
    validation = ARTIFACTS / 'validacao_inedita.json'
    result = read_json(validation)
    if (not result['promotion']['eligible']
            or result['registration_sha256'] != sha256(ARTIFACTS / 'registro_validacao.json')):
        raise ValueError('A confirmação humana exige aprovação na validação inédita congelada')
    return systems, {**identity, 'unseen_validation_sha256': sha256(validation)}


def blind_selection(systems):
    return {name: pilot_pt.run_spec(p['weights'], p['type_model'], p['context'])
            for name, p in systems.items()}


def freeze_blind(args):
    systems, identity = blind_identity()
    candidate = systems['candidato']
    if sha256(args.packet) != identity['protocol']['blind_packet_sha256']:
        raise ValueError('O pacote cego diverge do pacote cego reservado')
    for path in (args.first, args.second, args.reconciled, args.alias_review):
        if not path.is_file():
            raise FileNotFoundError(f'Documento obrigatório do protocolo ausente: {path.name}')
    args.validation_report = ARTIFACTS / 'selecao.json'
    args.validation = DATA / SELECTION
    selected = {**read_json(args.validation_report), 'selection': blind_selection(systems)}
    protocol = {**identity, 'comparison': 'cmas_vinculo_r9'}
    pilot_pt.freeze_annotations(args, selected, protocol, (candidate['type_model'],), candidate['aliases'],
                                additional_training_groups=pilot_profiles.profile_training_groups(systems))


def evaluate_blind(path):
    systems, identity = blind_identity()
    manifest = read_json(path / 'manifest.json')
    reference = path / 'reference.json'
    if (manifest['protocol'] != {**identity, 'comparison': 'cmas_vinculo_r9'}
            or manifest['packet_sha256'] != identity['protocol']['blind_packet_sha256']
            or manifest['test_identity'] != identity['protocol']['blind_test_identity']
            or manifest['selection'] != blind_selection(systems)
            or manifest['reference_sha256'] != sha256(reference)
            or manifest['validation_report_sha256'] != identity['selection_report_sha256']):
        raise ValueError('O protocolo cego congelado mudou')
    rows = read_json(reference)
    if manifest['test_identity'] != pilot_pt.test_identity(rows):
        raise ValueError('Identidade da transcrição cega divergente')
    validation = read_json(ARTIFACTS / 'validacao_inedita.json')['reference_fingerprints']
    current = reference_fingerprints(rows)
    assert_segment_groups_disjoint(validation['groups'], current['groups'])
    if set(validation['question_sha256']) & set(current['question_sha256']):
        raise ValueError('Uma pergunta do teste cego já ocorreu na validação sintética R9')
    output = path / 'results.json'
    with pilot_pt.evaluation_slot(rows, output) as registry:
        result = compare(rows, systems, audit_path=path / 'auditoria.jsonl')
        result.update(phase='teste_cego', independent_human_reference=True,
                      manifest_sha256=sha256(path / 'manifest.json'))
        pilot_pt.save_json(registry, result)
        pilot_pt.save_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('select')
    for name in ('freeze', 'validate'):
        commands.add_parser(name).add_argument('references', nargs='+', type=Path)
    blind = commands.add_parser('freeze-blind')
    for name in ('first', 'second', 'reconciled', 'alias-review', 'packet', 'output'):
        blind.add_argument(f'--{name}', required=True, type=Path)
    commands.add_parser('evaluate-blind').add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.command in ('select', 'freeze', 'validate'):
        with (ARTIFACTS / '.evaluation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == 'select':
                select()
            elif args.command == 'freeze':
                freeze(args.references)
            else:
                validate(args.references)
    elif args.command == 'freeze-blind':
        freeze_blind(args)
    else:
        evaluate_blind(args.directory)


if __name__ == '__main__':
    main()
