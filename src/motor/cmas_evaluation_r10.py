"""Evaluate R10 routing and weights separately, then test only the frozen candidate."""
import argparse
import fcntl
import gc
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256 as digest
from pathlib import Path

from motor import pilot_profiles, pilot_pt
from motor.anamnese import canonicalize_cmas_output, load_aliases
from motor.cmas_link_evaluation import (
    agreement,
    canonical_reference,
    reference_fingerprints,
    score,
)
from motor.cmas_link_training import LOSS_FILE, TRAIN_FILE, audit_errors, question_key
from motor.cmas_profile import CLASSIFICATION_BASELINE, inference_options, load_profile
from motor.cmas_refinement_evaluation import bounded_generate
from motor.data import CODE_ROOT, sha256
from motor.experiment_pt import adapter_hashes, data_file, validate_rows
from motor.model import pinned_model_path
from motor.pilot_pt import read_json, read_segment_dialogues, save_json
from motor.prepare_pt import save_jsonl
from motor.segment_type import (
    assert_segment_groups_disjoint,
    segment_groups,
    validate_disjoint,
)

ARTIFACTS = Path('artifacts/cmas-otimizacao-r10')
DATA = Path('data/cmas-otimizacao-r10')
R9 = Path('artifacts/cmas-otimizacao-r9')
RECIPE = Path('configs/lora_vinculo_r10.yaml')
STEPS = (75, 150)
BATCH_SIZE = 4


@dataclass(frozen=True)
class Trial:
    step: int = 0
    limits: bool = False
    joins: bool = False
    patient: bool = False

    @property
    def changes_bounds(self):
        return self.limits or self.joins or self.patient

    @property
    def unchanged_weights(self):
        if self.limits:
            return 'limites'
        if self.joins:
            return 'juncoes'
        return 'paciente' if self.patient else 'r9'


TRIALS = {
    'r9': Trial(),
    'paciente': Trial(patient=True),
    'juncoes': Trial(joins=True),
    'limites': Trial(limits=True),
    'passo75': Trial(step=75),
    'passo75_paciente': Trial(step=75, patient=True),
    'passo75_juncoes': Trial(step=75, joins=True),
    'passo75_limites': Trial(step=75, limits=True),
    'passo150': Trial(step=150),
    'passo150_paciente': Trial(step=150, patient=True),
    'passo150_juncoes': Trial(step=150, joins=True),
    'passo150_limites': Trial(step=150, limits=True),
}


def extraction(metrics):
    exact = metrics['cmas']['exact']
    return exact['slot_value_micro']['f1'], exact['attribute_micro']['f1']


def choose(reports):
    base = reports['r9']['metrics']
    base_concept, base_link = extraction(base)
    checks = {}
    for name, trial in TRIALS.items():
        if name == 'r9' or name not in reports:
            continue
        report = reports[name]
        metrics = report['metrics']
        concept, link = extraction(metrics)
        gate = metrics['gate']
        stage_control = reports[trial.unchanged_weights]['metrics']
        control_concept, control_link = extraction(stage_control)
        checks[name] = {
            'segmentation_gain': (metrics['macro_f1'] > base['macro_f1'] if trial.changes_bounds
                                  else metrics['macro_f1'] >= base['macro_f1']),
            'concept_regression': concept >= base_concept,
            'link_regression': link >= base_link,
            'extraction_gain': not trial.step or (concept > control_concept and link > control_link),
            'gate_regression': (gate['fp'] <= base['gate']['fp'] and gate['precision'] >= base['gate']['precision']
                                and gate['recall'] >= base['gate']['recall'] and metrics['coverage'] >= base['coverage']),
            'json_regression': (metrics['cmas']['valid_rate'] is not None and metrics['cmas']['valid_rate'] >= .99
                                and metrics['cmas']['valid_rate'] >= base['cmas']['valid_rate']),
            'clinical_regression': (metrics['unwarranted_acts'] <= base['unwarranted_acts']
                                    and metrics['diagnostics']['unexpected_clinical_outputs']
                                    <= base['diagnostics']['unexpected_clinical_outputs']),
            'critical': report['critical']['passed'] == report['critical']['total'] == 19,
            'individual_batch': report.get('agreement', {'passed': True})['passed'],
        }

    def rank(name):
        metrics = reports[name]['metrics']
        concept, link = extraction(metrics)
        trial = TRIALS[name]
        return not (trial.changes_bounds and trial.step), -link, -concept, -metrics['macro_f1'], trial.step

    good = [name for name, results in checks.items() if all(results.values())]
    return min(good, key=rank, default=None), checks


def source_dialogues():
    files = [R9 / f'referencia-{part}.jsonl' for part in ('a', 'b')]
    registry = read_json(R9 / 'registro_validacao.json')['references']
    if registry != [{'name': p.name, 'sha256': sha256(p)} for p in files]:
        raise ValueError('Os diálogos abertos da R9 mudaram')
    rows = [row for path in files for row in read_segment_dialogues(path, allow_inconclusive=True)]
    held_out = [row for row in rows if int(row['dialogue_id'].split('-')[3]) % 2 == 0]
    opened = [row for row in rows if int(row['dialogue_id'].split('-')[3]) % 2 != 0]
    validate_disjoint(opened, held_out)
    return opened, held_out


def reference_limits(rows):
    marked = {}
    for row in rows:
        reference = {t['id']: t for t in row['turns']}
        for turn in pilot_pt.inference_dialogue(row)['turns']:
            key = (turn['id'], turn['speaker'], turn['text'])
            spans = [(p['inicio'], p['fim']) for p in reference[turn['id']]['trechos']]
            if key in marked and marked[key] != spans:
                raise ValueError('Offsets conflitantes para a mesma fala no diagnóstico')
            marked[key] = spans

    def get_limits(turn, _limits):
        return marked[turn['id'], turn['speaker'], turn['text']]

    return get_limits


def load_inputs(selection):
    manifest_path = DATA / 'manifest.json'
    manifest = read_json(manifest_path)
    initial = load_profile(R9 / 'perfil_candidato.json')['weights']
    if manifest['initial_weights_sha256'] != sha256(initial):
        raise ValueError('O treino não referencia o adaptador R9 selecionado')
    receipt_path = ARTIFACTS / 'balanced_pt' / 'training.json'
    receipt = read_json(receipt_path)
    if (receipt['exit_code'] != 0 or receipt['iterations_completed'] != STEPS[-1]
            or receipt['examples_seen'] != 300 or receipt['data_manifest_sha256'] != sha256(manifest_path)
            or receipt['recipe_sha256'] != sha256(RECIPE)):
        raise ValueError('Recibo do LoRA R10 inválido')
    train = validate_rows(data_file(DATA, manifest, TRAIN_FILE))
    loss = validate_rows(data_file(DATA, manifest, LOSS_FILE))
    keys = {question_key(row['text']) for row in train + loss}
    selected = {question_key(t['text'][s['inicio']:s['fim']]) for d in selection for t in d['turns']
                for s in t['trechos'] if 'acts' in s}
    if any(len(key.split()) >= 4 for key in keys & selected):
        raise ValueError('O treino repete perguntas do desenvolvimento reservado')
    return train, loss, {'data_sha256': sha256(manifest_path), 'training_sha256': sha256(receipt_path)}


def trial_profile(base, trial):
    return {**base, 'boundary_r10': trial.limits, 'boundary_r10_joins': trial.joins,
            'boundary_r10_patient': trial.patient, 'weights': (
        (ARTIFACTS / 'balanced_pt' / 'adapters' / f'{trial.step:07}_adapters.safetensors').resolve()
        if trial.step else base['weights']
    )}


def protocol():
    old = load_profile(R9 / 'perfil_candidato.json')
    step700 = load_profile(CLASSIFICATION_BASELINE)
    if any(step700[key] != old[key] for key in ('type_model', 'aliases', 'canonicalize_values')):
        raise ValueError('As bases precisam compartilhar o dicionário e o limiar')
    tracked = ('cmas_boundary_r10.py', 'cmas_profile.py', 'cmas_evaluation_r10.py', 'cmas_link_evaluation.py',
               'cmas_link_training.py', 'cmas_link_training_r10.py',
               'pilot_profiles.py', 'cmas_administrative_scope.py', 'cmas_concept_grounding.py',
               'cmas_refinement_scope.py', 'cmas_refinement_evaluation.py', 'cmas_refinement_grounding.py',
               'cmas_refinement_attributes.py', 'cmas_coordination.py', 'student_request_scope.py',
               'patient_segmentation.py', 'patient_segmentation_context.py')
    registered = pilot_pt.protocol_hashes(pilot_pt.CONFIG, old['aliases'])
    registered['source_sha256'].update({name: sha256(Path(__file__).with_name(name)) for name in tracked})
    registered.update(r9_sha256=sha256(R9 / 'perfil_candidato.json'),
                      baseline_sha256=sha256(CLASSIFICATION_BASELINE), batch_size=BATCH_SIZE)
    return old, step700, registered


def generate(rows, classifier, systems, aliases, identity, stage, *, oracle=None):
    import mlx.core as mx

    profiles = defaultdict(dict)
    for name, profile in systems.items():
        profiles[profile['weights']][name] = profile
    result = {}
    mx.set_cache_limit(256 * 1024 * 1024)
    model = pinned_model_path()
    for weights, options in profiles.items():
        cache = ARTIFACTS / f'{stage}_{next(iter(options))}_predicoes.json'
        registered = {**identity, 'systems': list(options),
                      'weights': adapter_hashes(weights.parent, weights.name)}
        if not cache.exists():
            runtime = {name: inference_options(p, aliases) for name, p in options.items()}
            if oracle and 'limites_referencia' in runtime:
                runtime['limites_referencia']['boundary_override'] = oracle
            predictions, timings = pilot_pt.predict_validation_checkpoint(
                weights, {name: (classifier, p['context']) for name, p in options.items()},
                rows, model, BATCH_SIZE, cmas_aliases=aliases, inference=runtime, batch_generator=bounded_generate,
            )
            canonical = {name: [canonicalize_cmas_output(value, aliases) for value in outputs]
                         for name, outputs in predictions.items()}
            save_json(cache, {'identity': registered, 'predictions': canonical, 'timings': timings})
            gc.collect()
            mx.clear_cache()
        record = read_json(cache)
        if record['identity'] != registered:
            raise ValueError(f'Predições divergentes do protocolo atual em {cache.name}')
        result.update(record['predictions'])
    return result


def candidate_document(profile, groups_path):
    profile_data = read_json(R9 / 'perfil_candidato.json')
    weights = profile['weights']
    profile_data['systems']['candidate'].update({
        'weights': str(weights.relative_to(CODE_ROOT)),
        'adapter_hashes': adapter_hashes(weights.parent, weights.name),
        'boundary_r10': profile['boundary_r10'],
        'boundary_r10_joins': profile['boundary_r10_joins'],
        'boundary_r10_patient': profile['boundary_r10_patient'],
        'training_groups': {'path': str(groups_path.resolve().relative_to(CODE_ROOT)),
                            'sha256': sha256(groups_path)},
    })
    return profile_data


def select():
    output = ARTIFACTS / 'selecao.json'
    if output.exists():
        raise FileExistsError(output)
    base, _, frozen = protocol()
    opened, held = source_dialogues()
    train, loss, assets = load_inputs(held)
    old_groups = read_json(base['training_groups'])
    calibration = segment_groups(opened)
    groups = {
        'ids': sorted(set(old_groups['ids']) | set(calibration['ids']) | {r['dialogue_id'] for r in train + loss}),
        'digests': sorted(set(old_groups['digests']) | set(calibration['digests'])),
        'contrast_groups': sorted(set(old_groups['contrast_groups']) | set(calibration['contrast_groups'])
                                  | {r['group_id'] for r in train + loss}),
    }
    assert_segment_groups_disjoint(groups, segment_groups(held))
    aliases = load_aliases(base['aliases'])
    rows = canonical_reference(held, aliases)
    classifier = pilot_pt.load_frozen_classifier(base['type_model'], rows)
    if classifier.threshold != .28:
        raise ValueError('Limiar diferente de 0,28')
    profiles = {name: trial_profile(base, trial) for name, trial in TRIALS.items()}
    profiles['limites_referencia'] = base
    input_questions = {question_key(row['text']) for row in train + loss}
    identity = {**assets, 'protocol': frozen, 'selection': reference_fingerprints(rows),
                'training_questions_sha256': sorted(digest(k.encode()).hexdigest()
                                                   for k in input_questions if len(k.split()) >= 4)}
    predictions = generate(rows, classifier, profiles, aliases, identity, 'selecao', oracle=reference_limits(rows))
    reports = {name: score(rows, output, classifier, profiles[name], aliases) for name, output in predictions.items()}
    picked, checks = choose(reports)
    while picked:
        reports[picked]['agreement'] = agreement(rows, predictions[picked], classifier, profiles[picked], aliases)
        if reports[picked]['agreement']['passed']:
            break
        picked, checks = choose(reports)
    picked, checks = choose(reports)
    candidate = ARTIFACTS / 'perfil_candidato.json'
    if picked:
        groups_path = ARTIFACTS / 'grupos_treino.json'
        save_json(groups_path, groups)
        save_json(candidate, candidate_document(profiles[picked], groups_path))
    save_json(output, {**identity, 'dialogues': len(rows), 'questions': pilot_pt.check_annotations(rows),
                       'configurations': {name: pilot_pt.run_spec(p['weights'], p['type_model'], p['context'])
                                          for name, p in profiles.items()},
                       'systems': reports, 'checks': checks, 'selected': picked,
                       'candidate_sha256': sha256(candidate) if picked else None})
    print(f'Seleção no desenvolvimento: {picked or "sem variante elegível"}', flush=True)


def frozen_candidate():
    baseline, step700, current = protocol()
    selection_path = ARTIFACTS / 'selecao.json'
    selection = read_json(selection_path)
    profile_path = ARTIFACTS / 'perfil_candidato.json'
    if (not selection['selected'] or sha256(profile_path) != selection['candidate_sha256']
            or selection['protocol'] != current or selection['data_sha256'] != sha256(DATA / 'manifest.json')
            or selection['training_sha256'] != sha256(ARTIFACTS / 'balanced_pt' / 'training.json')):
        raise ValueError('O candidato e o protocolo devem corresponder à configuração selecionada')
    return {'candidato': load_profile(profile_path), 'r9': baseline, 'bilingue_700': step700}, {
        'selection_sha256': sha256(selection_path), 'candidate_sha256': sha256(profile_path), 'protocol': current,
    }


def registered_references():
    reservation_path = R9 / 'registro_proxima_amostra.json'
    reservation = read_json(reservation_path)
    if (reservation['evaluated'] or reservation['independent_human_reference']
            or reservation['r9_unseen_sha256'] != sha256(R9 / 'validacao_inedita.json')):
        raise ValueError('A amostra reservada precisa ser sintética e inédita')
    files = [Path(r['file']) for r in reservation['references']]
    if any(sha256(path) != entry['sha256'] for path, entry in zip(files, reservation['references'], strict=True)):
        raise ValueError('A referência reservada diverge dos hashes registrados anteriormente')
    return files, reservation


def freeze():
    output = ARTIFACTS / 'registro_validacao.json'
    if output.exists():
        raise FileExistsError(output)
    _, identity = frozen_candidate()
    _, scheduled = registered_references()
    save_json(output, {**identity, 'reservation': scheduled})


def compare_unseen():
    output = ARTIFACTS / 'validacao_inedita.json'
    if output.exists():
        raise FileExistsError(output)
    systems, identity = frozen_candidate()
    files, scheduled = registered_references()
    registration_path = ARTIFACTS / 'registro_validacao.json'
    if read_json(registration_path) != {**identity, 'reservation': scheduled}:
        raise ValueError('O candidato ou a amostra foram alterados após o congelamento')
    parts = [read_segment_dialogues(path, allow_inconclusive=True) for path in files]
    validate_disjoint(*parts)
    raw_rows = [row for part in parts for row in part]
    questions = pilot_pt.check_annotations(raw_rows)
    if (len(raw_rows) != scheduled['dialogues'] or questions != scheduled['questions']
            or any(r.get('synthetic') is not True or r.get('independent_human') is not False for r in raw_rows)):
        raise ValueError('A composição da amostra inédita diverge do manifesto')
    group = segment_groups(raw_rows)
    for previous in source_dialogues():
        assert_segment_groups_disjoint(segment_groups(previous), group)
    for past in pilot_profiles.profile_training_groups(systems):
        assert_segment_groups_disjoint(past, group)
    prior = read_json(R9 / 'validacao_inedita.json')['reference_fingerprints']
    trained = read_json(ARTIFACTS / 'selecao.json')['training_questions_sha256']
    known = set(prior['question_sha256']) | set(trained)
    if known & set(reference_fingerprints(raw_rows)['question_sha256']):
        raise ValueError('A referência inédita repete perguntas de desenvolvimento ou treino')
    base = systems['candidato']
    aliases = load_aliases(base['aliases'])
    rows = canonical_reference(raw_rows, aliases)
    classifier = pilot_pt.load_frozen_classifier(base['type_model'], rows)
    predictions = generate(rows, classifier, systems, aliases, identity, 'validacao')
    reports = {name: score(rows, output, classifier, systems[name], aliases) for name, output in predictions.items()}
    counts = {name: pilot_profiles.dialogue_counts(rows, output, aliases) for name, output in predictions.items()}
    bootstrap = pilot_profiles.paired_bootstrap(counts)
    promotion = pilot_profiles.promotion_report(reports, bootstrap, final=True)
    delta = reports['candidato']['metrics']['unwarranted_acts'] - reports['bilingue_700']['metrics']['unwarranted_acts']
    promotion['checks']['unwarranted_act_delta'] = {'value': delta, 'max': 0, 'passed': delta <= 0}
    promotion['checks']['individual_batch_agreement'] = agreement(rows, predictions['candidato'],
                                                                  classifier, base, aliases)
    promotion['eligible'] = all(check['passed'] for check in promotion['checks'].values())
    audit = ARTIFACTS / 'auditoria_validacao.jsonl'
    save_jsonl(audit, list(audit_errors(rows, predictions['candidato'], aliases)))
    save_json(output, {'registration_sha256': sha256(registration_path), 'independent_human_reference': False,
                       'dialogues': len(rows), 'questions': questions, 'systems': reports,
                       'paired_bootstrap': bootstrap, 'promotion': promotion, 'audit_sha256': sha256(audit)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('select', 'freeze', 'validate'))
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / '.evaluation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'select': select, 'freeze': freeze, 'validate': compare_unseen}[args.command]()


if __name__ == '__main__':
    main()
