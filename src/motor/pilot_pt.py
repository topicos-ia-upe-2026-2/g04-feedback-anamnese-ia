"""Treina tipos por trecho e controla a revisão e a avaliação do piloto brasileiro."""
import argparse
import fcntl
import json
import time
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256 as digest
from pathlib import Path

from motor.anamnese import (
    classify_dialogue,
    concept_key,
    load_aliases,
    parse_text_dialogue,
    quality_issue,
    unique_object,
    validate_dialogue,
)
from motor.data import CODE_ROOT, read_jsonl, sha256
from motor.evaluate import act_set, prf, score_predictions
from motor.experiment_pt import (
    ADAPTER_WEIGHTS,
    adapter_hashes,
    candidate_extractor,
    data_file,
    row_ids_digest,
)
from motor.model import (
    MODEL_ID,
    MODEL_REVISION,
    TEMPLATE_SHA256,
    build_messages,
    parse_output,
    pinned_model_path,
    validate_acts,
)
from motor.prepare_pt import generate_batch, save_json
from motor.segment_type import (
    EVALUATION_RUBRIC,
    assert_segment_groups_disjoint,
    collect_turns,
    iter_gold_spans,
    read_segment_dialogues,
    score_critical,
    segment_groups,
    validate_disjoint,
    validate_spans,
    write_report,
)
from motor.segments import unquoted_text
from motor.turn_type import (
    SPEAKERS,
    TURN_TYPES,
    TurnTypeModel,
    fit_weights,
    segment_feature_counts,
)

EXAMPLES = CODE_ROOT / 'examples/classificacao_piloto'
CONFIG = CODE_ROOT / 'configs/classificacao_pt_v1.json'
ALIASES = CODE_ROOT / 'configs/cmas_equivalencias_v1.json'
CRITICAL = CODE_ROOT / 'examples/anamneses_trechos_criticos.jsonl'
LEGACY_DATA = CODE_ROOT / 'examples/anamneses_trechos_pt'
MODES = ('duas_falas', 'mesma_fala')
MIN_DIALOGUES, MIN_QUESTIONS = 24, 100
EVALUATED_TESTS = CODE_ROOT / 'data/.avaliacoes_classificacao_piloto'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_object)


def equivalent_acts(acts, aliases):
    return [dict(act, value=concept_key(act['slot'], act['value'], aliases)[1]) for act in acts]


def check_annotations(dialogues):
    count = 0
    for dialogue in dialogues:
        for turn in dialogue['turns']:
            for span in turn['trechos']:
                target = turn['speaker'] == 'student' and span['tipo'] == 'pergunta'
                if ('acts' in span) != target:
                    raise ValueError('Cada pergunta do estudante precisa de atos CMAS, inclusive uma lista vazia')
                if target:
                    validate_acts(span['acts'])
                    count += 1
                for flag in ('contextual', 'same_turn'):
                    if flag in span and (not target or type(span[flag]) is not bool):
                        raise ValueError(f'Marcação contextual inválida: {flag}')
                if span.get('same_turn') and (not span.get('contextual') or span is turn['trechos'][0]):
                    raise ValueError('Uma referência na mesma fala precisa de trecho anterior e flag contextual')
    return count


def span_key(span):
    return span['inicio'], span['fim']


def compare_spans(dialogues, predictions):
    for dialogue, prediction in zip(dialogues, predictions, strict=True):
        for expected, actual in collect_turns([dialogue], [prediction]):
            gold = {span_key(span): span for span in expected['trechos']}
            inferred = {span_key(span): span for span in actual['trechos']}
            mixed = len({span['tipo'] for span in gold.values() if span['tipo'] is not None}) > 1
            noise = any(quality_issue(expected, expected['text'][start:end])
                        for start, end in gold) or actual['speaker'] not in SPEAKERS or any(
                char in expected['text'] for char in ('\r', '\t', '\u00a0'))
            for start, end in sorted(gold.keys() | inferred.keys()):
                reference, attempt = gold.get((start, end), {}), inferred.get((start, end), {})
                excerpt = expected['text'][start:end]
                groups = {
                    'mixed': mixed,
                    'indirect': 'acts' in reference and '?' not in unquoted_text(excerpt),
                    'contextual': reference.get('contextual', False),
                    'same_turn': reference.get('same_turn', False),
                    'noise': noise,
                }
                yield (dialogue['dialogue_id'], expected['id'], start, end), reference, attempt, groups


def pair_metrics(pairs):
    tp = fp = fn = 0
    for expected, actual in pairs:
        tp += bool(expected and actual)
        fp += bool(actual and not expected)
        fn += bool(expected and not actual)
    return prf(tp, fp, fn)


def analysis_metrics(rows, aliases):
    labels = [(expected.get('tipo'), actual.get('tipo')) for _, expected, actual, _ in rows]
    per_type = {label: pair_metrics((expected == label, actual == label) for expected, actual in labels)
                for label in TURN_TYPES}
    gold_count = sum(expected is not None for expected, _ in labels)
    gate_pairs = [('acts' in expected, actual.get('encaminhado_cmas', False))
                  for _, expected, actual, _ in rows]
    samples = [(expected.get('acts', []), actual.get('atos_cmas'), target, forwarded)
               for (_, expected, actual, _), (target, forwarded) in zip(rows, gate_pairs) if target or forwarded]
    attempts = sum(forwarded for _, _, _, forwarded in samples)
    invalid = sum(forwarded and actual is None for _, actual, _, forwarded in samples)
    concepts = [row[0] for row in samples]
    outputs = [row[1] for row in samples]

    def extraction_scores(expected, actual):
        result = score_predictions(expected, actual)
        questions = [(gold, predicted) for gold, predicted, row in zip(expected, actual, samples) if row[2]]
        exact = sum(predicted is not None and act_set(gold) == act_set(predicted) for gold, predicted in questions)
        result.update(exact_questions=exact, gold_questions=len(questions),
                      exact_question_accuracy=exact / len(questions) if questions else None)
        # The gate may skip gold questions. Their errors affect F1, but they are not extraction attempts.
        result.pop('json_schema_valid_rate')
        result.pop('invalid_outputs')
        return result

    return {
        'gold_spans': gold_count,
        'coverage': sum(expected is not None and actual is not None for expected, actual in labels)
        / gold_count if gold_count else None,
        'macro_f1': sum(score['f1'] for score in per_type.values()) / len(TURN_TYPES),
        'per_type': per_type, 'gate': pair_metrics(gate_pairs),
        'cmas': {
            'attempts': attempts, 'invalid': invalid, 'valid_rate': (attempts - invalid) / attempts if attempts else None,
            'exact': extraction_scores(concepts, outputs) if samples else None,
            'equivalent': extraction_scores(
                [equivalent_acts(acts, aliases) for acts in concepts],
                [equivalent_acts(acts, aliases) if acts is not None else None for acts in outputs],
            ) if samples else None,
        },
    }


def score_dialogues(dialogues, predictions, aliases):
    if len(dialogues) != len(predictions):
        raise ValueError('A quantidade de diálogos avaliados mudou')
    rows = list(compare_spans(dialogues, predictions))
    result = analysis_metrics(rows, aliases)
    result['slices'] = {name: analysis_metrics([row for row in rows if row[3][name]], aliases)
                        for name in ('mixed', 'indirect', 'contextual', 'same_turn', 'noise')}
    errors, reasons = [], Counter()
    for key, expected, actual, _ in rows:
        reasons.update(actual.get('motivos', ()))
        if (expected.get('tipo') != actual.get('tipo')
                or (('acts' in expected or actual.get('encaminhado_cmas'))
                    and (actual.get('atos_cmas') is None
                         or act_set(expected.get('acts', [])) != act_set(actual['atos_cmas'])))):
            errors.append({'dialogue_id': key[0], 'turn_id': key[1], 'inicio': key[2], 'fim': key[3],
                           'tipo_esperado': expected.get('tipo'), 'tipo_previsto': actual.get('tipo'),
                           'motivos': actual.get('motivos', [])})
    result.update(error_count=len(errors), error_reasons=dict(reasons), errors=errors)
    return result


def prefer_same_turn(primary, alternative):
    baseline = primary['slices']['same_turn']['cmas']['exact']
    candidate = alternative['slices']['same_turn']['cmas']['exact']
    if baseline is None or candidate is None:
        return False
    measures = ('slot_value_micro', 'attribute_micro')
    gains = [candidate[key]['tp'] - baseline[key]['tp'] for key in measures]
    baseline_total, candidate_total = primary['cmas']['exact'], alternative['cmas']['exact']
    return (alternative['cmas']['invalid'] <= primary['cmas']['invalid']
            and min(gains) >= 0 and sum(gains) > 0
            and all(candidate_total[key]['fp'] <= baseline_total[key]['fp'] for key in measures)
            and all(candidate_total[key]['tp'] >= baseline_total[key]['tp'] for key in measures))


def inference_dialogue(dialogue):
    turns = []
    for turn in dialogue['turns']:
        source = {key: turn[key] for key in ('id', 'speaker', 'text', 'origem', 'qualidade') if key in turn}
        if 'source_role' in turn:
            source['speaker'] = turn['source_role']
            source['qualidade'] = turn.get('source_quality', 'ok')
        turns.append(source)
    return {**dialogue, 'turns': turns}


def run_dialogues(dialogues, classifier, extractor, aliases, context):
    predictions, seconds = predict_dialogues(dialogues, classifier, extractor, context)
    result = score_dialogues(dialogues, predictions, aliases)
    result['seconds_per_dialogue'] = seconds
    result['mean_seconds_per_dialogue'] = sum(seconds.values()) / len(seconds)
    return result


def predict_dialogues(dialogues, classifier, extractor, context, *, aliases=None, canonicalize=False,
                      inference=None):
    from motor.anamnese import canonicalize_cmas_output

    predictions, seconds = [], {}
    for dialogue in dialogues:
        tick = time.perf_counter()
        output = classify_dialogue(inference_dialogue(dialogue), classifier, extractor, EVALUATION_RUBRIC,
                                   cmas_context=context, cmas_aliases=aliases, **(inference or {}))
        predictions.append(canonicalize_cmas_output(output, aliases or {}) if canonicalize else output)
        seconds[dialogue['dialogue_id']] = time.perf_counter() - tick
    return predictions, seconds


def fit_type(output, train_paths, dev):
    train = [row for path in train_paths for row in read_segment_dialogues(path)]
    validation = read_segment_dialogues(dev, allow_inconclusive=True)
    train_groups, dev_groups = validate_disjoint(train, validation)
    fit = TurnTypeModel(
        *fit_weights(list(iter_gold_spans(train)), features=segment_feature_counts), 0.0,
        {'train': train_groups, 'valid': dev_groups}, unit='segment',
        experiment={'train_sha256': [sha256(path) for path in train_paths], 'validation_sha256': sha256(dev)},
    )
    def empty_extractor(text, history):
        return []

    metrics = {}
    for threshold in (step / 40 for step in range(12, 37)):
        fit.threshold = threshold
        report = run_dialogues(validation, fit, empty_extractor, {}, 'duas_falas')
        metrics[threshold] = {key: report[key] for key in ('coverage', 'macro_f1', 'gate')}
    minimum = read_json(CONFIG)['targets']['coverage']
    eligible = [threshold for threshold, score in metrics.items() if score['coverage'] >= minimum]
    if not eligible:
        raise ValueError('Nenhum limiar alcançou a cobertura mínima na validação')

    def ranking(threshold):
        score = metrics[threshold]
        return score['gate']['f1'], score['macro_f1'], score['coverage'], -threshold

    fit.threshold = max(eligible, key=ranking)
    fit.save(output)
    return {'provenance': fit.experiment, 'trained_dialogues': len(train), 'validation_dialogues': len(validation),
            'threshold': fit.threshold, 'thresholds': metrics, 'model_sha256': sha256(output)}


def review_packet(dialogues):
    def transcript_turn(turn):
        source = {'id': turn['id'], 'text': turn['text'],
                  'source_role': turn.get('source_role', turn.get('speaker'))}
        if 'source_quality' in turn or ('source_role' not in turn and 'qualidade' in turn):
            source['source_quality'] = turn.get('source_quality', turn.get('qualidade'))
        return source

    return [{'dialogue_id': row['dialogue_id'], 'contrast_group': row['contrast_group'],
             'turns': [transcript_turn(turn) for turn in row['turns']]} for row in dialogues]


def test_identity(dialogues):
    packet = json.dumps(review_packet(dialogues), ensure_ascii=False, sort_keys=True)
    return digest(packet.encode()).hexdigest()


def read_review(path, source, *, reconciled=False):
    record = read_json(path)
    reviewer = record.get('reviewer_id')
    if (not isinstance(reviewer, str) or not reviewer.strip() or record.get('human') is not True
            or record.get('assistance')
            or (record.get('blind') is not True and not reconciled) or record.get('source_sha256') != sha256(source)):
        raise ValueError('Revisão humana sem identificação, declaração de independência ou hash da fonte')
    dialogues = record['dialogues']
    if review_packet(dialogues) != read_json(source):
        raise ValueError('A revisão deve preservar a transcrição, a ordem e os grupos do pacote cego')
    for dialogue in dialogues:
        validate_dialogue(dialogue)
        for turn in dialogue['turns']:
            validate_spans(turn, allow_inconclusive=True)
    check_annotations(dialogues)
    return record


def annotation_changes(first, second):
    def annotations(dialogues):
        return {(row['dialogue_id'], turn['id']): (turn['speaker'], turn.get('qualidade', 'ok'), turn['trechos'])
                for row in dialogues for turn in row['turns']}

    left, right = annotations(first), annotations(second)
    return {key for key in left.keys() | right.keys() if left.get(key) != right.get(key)}


def compare_reviews(first, second):
    return [f'{dialogue}/{turn}' for dialogue, turn in sorted(annotation_changes(first, second))]


def review_agreement(first, second):
    speaker_matches = turn_count = span_matches = type_matches = first_count = second_count = 0
    first_acts, second_acts = [], []
    for left, right in collect_turns(first, second):
        turn_count += 1
        speaker_matches += left['speaker'] == right['speaker']
        a = {span_key(span): span for span in left['trechos']}
        b = {span_key(span): span for span in right['trechos']}
        common = a.keys() & b.keys()
        first_count += len(a)
        second_count += len(b)
        span_matches += len(common)
        type_matches += sum(a[key]['tipo'] == b[key]['tipo'] for key in common)
        for key in a.keys() | b.keys():
            gold, predicted = a.get(key, {}), b.get(key, {})
            if 'acts' in gold or 'acts' in predicted:
                first_acts.append(gold.get('acts', []))
                second_acts.append(predicted.get('acts', []))
    scores = score_predictions(first_acts, second_acts) if first_acts else {}
    return {
        'speaker': {'matched': speaker_matches, 'total': turn_count},
        'boundaries': prf(span_matches, second_count - span_matches, first_count - span_matches),
        'types_on_matched_boundaries': {'matched': type_matches, 'total': span_matches},
        'cmas': {key: scores.get(key) for key in ('act_micro', 'slot_value_micro', 'attribute_micro')},
    }


def runtime_critical(*, inference=None):
    """Exercise input and failure contracts independent of any adapter predictions."""
    original = ('Entrevistadora: Você na\u0303o tomou\r\n  0,5 mg, p. ex. ontem?\r\n'
                'Paciente: Ele disse “Tomou?” e eu disse que não.\r\n'
                'Falante indefinido: [inaudi\u0301vel].\r\n'
                'Médica: [interrompido]. Voltou a tossir? Percebeu algo mais?')
    calls = []

    def classifier(text, speaker, history):
        return 'pergunta' if speaker == 'student' else 'resposta'

    classifier.unit = 'segment'

    def extractor(text, history):
        calls.append(text)
        if text == 'Percebeu algo mais?':
            return parse_output('[')
        return [{'slot': 'symptom', 'value': 'cough', 'attributes': []}]

    rubric = {'id': 'critical', 'itens': [{'id': 'known', 'slot': 'symptom'},
                                         {'id': 'unknown', 'slot': 'medication'}]}
    output = classify_dialogue(parse_text_dialogue(original, 'critical'), classifier, extractor, rubric,
                               **(inference or {}))
    turns = output['turns']
    checks = {
        'meaning_and_line_wrap': len(calls) == 3 and calls[0] == 'Você não tomou 0,5 mg, p. ex. ontem?',
        'quoted_question': len(turns[1]['trechos']) == 1 and not turns[1]['encaminhado_cmas'],
        'original_evidence': output['texto_original'] == original and all(
            part['text'] == original[part['origem']['inicio']:part['origem']['fim']]
            for turn in turns for part in turn['trechos']),
        'unknown_speaker': set(turns[2]['motivos']) == {'fala_inaudivel', 'falante_indefinido'},
        'interrupted_and_invalid': output['status_analise'] == 'inconclusivo'
        and turns[3]['motivos'] == ['fala_interrompida', 'json_cmas_invalido'],
        'evidence_without_omission': [item['status'] for item in output['resumo_roteiro']]
        == ['investigado', 'inconclusivo'],
    }
    try:
        parse_text_dialogue('Paciente: Entendi.\nEquipe: Pode continuar.', 'critical')
    except ValueError as exc:
        checks['invalid_input_location'] = 'Linha 2, coluna 1' in str(exc)
    else:
        checks['invalid_input_location'] = False
    return {'total': len(checks), 'passed': sum(checks.values()), 'checks': checks}


def protocol_hashes(config, aliases):
    names = ('pilot_pt.py', 'anamnese.py', 'segments.py', 'segment_type.py', 'turn_type.py', 'model.py',
             'evaluate.py', 'experiment_pt.py', 'prepare_pt.py', 'prepare_paired.py')
    return {
        'config_sha256': sha256(config), 'aliases_sha256': sha256(aliases),
        'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'template_sha256': TEMPLATE_SHA256,
        'source_sha256': {name: sha256(CODE_ROOT / 'motor' / name) for name in names},
        'critical_sha256': sha256(CRITICAL),
    }


def critical_report(classifier, *, inference=None):
    legacy = score_critical(read_segment_dialogues(CRITICAL, allow_inconclusive=True), classifier,
                            inference=inference)
    runtime = runtime_critical(inference=inference)
    return {'type': legacy, 'runtime': runtime, 'passed': legacy['passed'] + runtime['passed'],
            'total': legacy['total'] + runtime['total']}


def load_classifier(path, dialogues):
    model = TurnTypeModel.load(path)
    if model.unit != 'segment':
        raise ValueError('Este piloto exige um classificador por trecho')
    groups = segment_groups(dialogues)
    # The fitted classifier may have used this validation set for its confidence threshold.
    assert_segment_groups_disjoint(model.fitted_groups['train'], groups)
    return model


def run_spec(path, type_path, context):
    return {
        'weights': path.name, 'adapter_hashes': adapter_hashes(path.parent, path.name),
        'type_model_sha256': sha256(type_path), 'cmas_context': context,
    }


def evaluate_spec(path, spec, classifier, dialogues, aliases, model_path):
    if adapter_hashes(path.parent, path.name) != spec['adapter_hashes']:
        raise ValueError(f'Adaptador diferente do avaliado na validação: {path.name}')
    start = time.perf_counter()
    with candidate_extractor(path.parent, path.name, model_path) as extractor:
        load_seconds = time.perf_counter() - start
        report = run_dialogues(dialogues, classifier, extractor, aliases, spec['cmas_context'])
    report['load_seconds'] = load_seconds
    return report


def predict_validation_checkpoint(path, settings, dialogues, model_path, batch_size, *, cmas_aliases=None,
                                  inference=None, batch_generator=None):
    """Generate each unique validation request once per checkpoint and replay its strict parse."""
    requests = {}

    def collect(text, history):
        prompt = build_messages(text, history)
        requests[json.dumps(prompt, ensure_ascii=False)] = prompt
        return []

    inference = inference or {}
    for name, (classifier, context) in settings.items():
        for row in dialogues:
            classify_dialogue(inference_dialogue(row), classifier, collect, EVALUATION_RUBRIC,
                              cmas_context=context, cmas_aliases=cmas_aliases, **inference.get(name, {}))
    tick = time.perf_counter()
    if requests:
        with candidate_extractor(path.parent, path.name, model_path) as backend:
            generate = batch_generator or generate_batch
            responses = generate(backend, list(requests.values()), 192, batch_size)
        if len(responses) != len(requests):
            raise RuntimeError('O extrator devolveu uma quantidade de respostas diferente da validação')
    else:
        responses = []
    generated = dict(zip(requests, responses))
    generation_seconds = time.perf_counter() - tick

    def extract(text, history):
        return parse_output(generated[json.dumps(build_messages(text, history), ensure_ascii=False)])

    predictions = {
        name: [classify_dialogue(inference_dialogue(row), classifier, extract, EVALUATION_RUBRIC,
                                 cmas_context=context, cmas_aliases=cmas_aliases,
                                 **inference.get(name, {})) for row in dialogues]
        for name, (classifier, context) in settings.items()
    }
    return predictions, {'unique_requests': len(requests), 'seconds': generation_seconds}


def evaluate_validation_checkpoint(path, settings, dialogues, aliases, model_path, batch_size):
    predictions, batch = predict_validation_checkpoint(path, settings, dialogues, model_path, batch_size)
    return {name: {**score_dialogues(dialogues, inferred, aliases), 'batch_inference': batch}
            for name, inferred in predictions.items()}


def candidate_ranking(report, minimum_validity):
    metrics = report['cmas']['exact']
    validity = report['cmas']['valid_rate'] or 0
    return validity >= minimum_validity, metrics['attribute_micro']['f1'], metrics['slot_value_micro']['f1'], validity


def paired_checkpoints(root, data, recipe):
    paths = {variant: root / variant for variant in ('balanced_en', 'balanced_pt')}
    runs = {name: read_json(path / 'training.json') for name, path in paths.items()}
    if any(run['variant'] != name or run['exit_code'] != 0 or run['iterations_completed'] != 800
           or run['recipe_sha256'] != sha256(recipe) for name, run in runs.items()):
        raise ValueError('Os dois ajustes pareados precisam de 800 passos da receita versionada')
    for key in ('validation_sha256', 'model_revision', 'template_sha256'):
        if runs['balanced_en'][key] != runs['balanced_pt'][key]:
            raise ValueError(f'As rodadas pareadas diferem em {key}')
    training = {}
    for name, variant in (('balanced_en', 'ingles'), ('balanced_pt', 'bilingue')):
        source = data / variant
        manifest_path = source / 'manifest.json'
        manifest = read_json(manifest_path)
        rows_file = data_file(source, manifest, f'{name}/train_rows.jsonl')
        rows = read_jsonl(rows_file)
        if (runs[name]['data_sha256'] != sha256(rows_file)
                or runs[name]['data_manifest_sha256'] != sha256(manifest_path)
                or runs[name]['source_rows_ids_sha256'] != row_ids_digest(rows)):
            raise ValueError(f'Os dados de {name} diferem dos dados do treino')
        if name == 'balanced_pt' and not manifest['translation_review']['complete']:
            raise ValueError('A rodada bilíngue precisa da revisão do MediTOD traduzido')
        training[name] = rows
    english, bilingual = training['balanced_en'], training['balanced_pt']
    if (len(english) != 1000 or len(bilingual) != 1000
            or any(left['language'] != 'en' or (left['dialogue_id'], left['uid'], left['acts'])
                   != (right['dialogue_id'], right['uid'], right['acts'])
                   or (right['language'] == 'en' and left != right) for left, right in zip(english, bilingual))
            or Counter(row['language'] for row in bilingual) != {'en': 500, 'pt': 500}):
        raise ValueError('Os ajustes precisam dos mesmos exemplos e rótulos na mesma ordem, com 500 traduções')
    result = {name: sorted((path / 'adapters').glob('[0-9]*_adapters.safetensors'))
              for name, path in paths.items()}
    expected = [f'{step:07d}_adapters.safetensors' for step in range(100, 801, 100)]
    if any([path.name for path in files] != expected for files in result.values()):
        raise ValueError('Falta pelo menos um checkpoint da receita pareada')
    return result, runs


def validate_candidates(args):
    validation = read_segment_dialogues(args.validation, allow_inconclusive=True)
    question_count = check_annotations(validation)
    reference = load_classifier(args.reference_type, validation)
    expanded = load_classifier(args.type_model, validation)
    aliases = load_aliases(args.aliases)
    protocol = protocol_hashes(args.config, args.aliases)
    config = read_json(args.config)
    primary_context = config['default_cmas_context']
    models = {'current': (reference, args.reference_type), 'expanded': (expanded, args.type_model)}
    report = {'protocol': protocol, 'validation_sha256': sha256(args.validation),
              'dialogues': len(validation), 'gold_questions': question_count,
              'critical': {name: critical_report(model) for name, (model, _) in models.items()},
              'type_models': {name: sha256(path) for name, (_, path) in models.items()},
              'selection': {}, 'reports': {}}
    if args.type_only:
        def empty_extractor(text, history):
            return []

        for name, (classifier, _) in models.items():
            scored = run_dialogues(validation, classifier, empty_extractor, aliases, primary_context)
            # A stub measures routing but provides no evidence about the extractor.
            scored.pop('cmas')
            scored.pop('errors')
            scored.pop('error_count')
            scored['slices'] = {group: {key: value for key, value in metrics.items() if key != 'cmas'}
                                for group, metrics in scored['slices'].items()}
            report['reports'][name] = scored
        return report

    adapter = args.reference_adapter / ADAPTER_WEIGHTS
    recipe = CODE_ROOT / 'configs/lora_trechos_pt.yaml'
    if args.trained_runs and not args.paired_data:
        raise ValueError('Informe --paired-data para verificar a paridade dos dados de treino')
    paired, runs = (paired_checkpoints(args.trained_runs, args.paired_data, recipe)
                    if args.trained_runs else ({}, {}))
    report['paired_training'] = runs
    model_path = pinned_model_path()
    spec = run_spec(adapter, args.reference_type, 'dois_trechos')
    report['selection']['current'] = spec
    if args.batch_size < 1:
        raise ValueError('O lote da validação deve ser positivo')
    minimum = config['targets']['valid_cmas']
    for name, weights in {'expanded_lora04': [adapter], **paired}.items():
        results = {}
        for path in weights:
            settings = {context: (expanded, context) for context in MODES}
            if name == 'expanded_lora04':
                settings['current'] = reference, 'dois_trechos'
            entry = evaluate_validation_checkpoint(path, settings, validation, aliases, model_path, args.batch_size)
            if 'current' in entry:
                report['reports']['current'] = entry.pop('current')
            print(f'Validação concluída: {name}/{path.name}', flush=True)
            alternative = prefer_same_turn(entry['duas_falas'], entry['mesma_fala'])
            chosen_context = 'mesma_fala' if alternative else primary_context
            results[path.name] = {'selected_context': chosen_context, 'contexts': entry}
        chosen = max(weights, key=lambda path: candidate_ranking(
            results[path.name]['contexts'][results[path.name]['selected_context']], minimum))
        chosen_context = results[chosen.name]['selected_context']
        report['selection'][name] = run_spec(chosen, args.type_model, chosen_context)
        report['reports'][name] = results
    return report


def verify_reconciliation(first, second, reconciliation):
    if first['reviewer_id'].strip().casefold() == second['reviewer_id'].strip().casefold():
        raise ValueError('Forneça a revisão de duas pessoas distintas')
    differences = annotation_changes(first['dialogues'], second['dialogues'])
    changes = annotation_changes(first['dialogues'], reconciliation['dialogues'])
    required = {f'{row}/{turn}' for row, turn in differences | changes}
    notes = reconciliation.get('resolutions')
    if (not isinstance(notes, dict) or notes.keys() != required
            or not all(isinstance(note, str) and note.strip() for note in notes.values())):
        raise ValueError('Explique cada divergência ou alteração no registro de conciliação')


def freeze_reference(args):
    report = read_json(args.validation_report)
    protocol = protocol_hashes(args.config, args.aliases)
    if (report['protocol'] != protocol
            or set(report.get('selection', {})) != {'current', 'expanded_lora04', 'balanced_en', 'balanced_pt'}):
        raise ValueError('Conclua a seleção dos dois ajustes pareados somente na validação')
    if report['type_models'] != {'current': sha256(args.reference_type), 'expanded': sha256(args.type_model)}:
        raise ValueError('Os classificadores diferem dos usados na validação')
    freeze_annotations(args, report, protocol, (args.reference_type, args.type_model), args.aliases)


def freeze_annotations(args, report, protocol, type_paths, aliases, *, additional_training_groups=()):
    initial = read_review(args.first, args.packet)
    independent = read_review(args.second, args.packet)
    reconciliation = read_review(args.reconciled, args.packet, reconciled=True)
    review_hashes = {'first': sha256(args.first), 'second': sha256(args.second)}
    if reconciliation.get('blind') is not False or reconciliation.get('review_sha256') != review_hashes:
        raise ValueError('A conciliação deve registrar revisão aberta e os hashes das fichas A e B')
    verify_reconciliation(initial, independent, reconciliation)
    alias_review = read_json(args.alias_review)
    if (alias_review.get('reviewed') is not True or not isinstance(alias_review.get('reviewer_id'), str)
            or not alias_review['reviewer_id'].strip() or alias_review.get('aliases_sha256') != sha256(aliases)):
        raise ValueError('O dicionário precisa de um registro de revisão vinculado ao hash')
    rows = reconciliation['dialogues']
    questions = check_annotations(rows)
    if len(rows) < MIN_DIALOGUES or questions < MIN_QUESTIONS:
        raise ValueError('O teste precisa de pelo menos 24 diálogos e 100 trechos de pergunta do estudante')
    if len({row['dialogue_id'] for row in rows}) != len(rows):
        raise ValueError('O teste precisa de diálogos distintos')
    previous_paths = [
        LEGACY_DATA / 'train.jsonl', LEGACY_DATA / 'valid.jsonl', LEGACY_DATA / 'test.jsonl',
        EXAMPLES / 'train_extra.jsonl', args.validation,
    ]
    if sha256(args.validation) != report['validation_sha256']:
        raise ValueError('A validação difere da utilizada na seleção')
    for path in previous_paths:
        historical = read_segment_dialogues(path, allow_inconclusive=True)
        assert_segment_groups_disjoint(segment_groups(historical), segment_groups(rows))
    for groups in additional_training_groups:
        assert_segment_groups_disjoint(groups, segment_groups(rows))
    for path in type_paths:
        load_frozen_classifier(path, rows)
    selection = report['selection']
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = args.output / 'reference.json'
    save_json(frozen, rows)
    save_json(args.output / 'manifest.json', {
        'protocol': protocol, 'selection': selection,
        'validation_report_sha256': sha256(args.validation_report), 'validation_sha256': report['validation_sha256'],
        'packet_sha256': sha256(args.packet), 'test_identity': test_identity(rows),
        'first_review_sha256': review_hashes['first'],
        'second_review_sha256': review_hashes['second'], 'reconciled_sha256': sha256(args.reconciled),
        'alias_review_sha256': sha256(args.alias_review), 'reference_sha256': sha256(frozen),
        'dialogues': len(rows), 'gold_questions': questions, 'divergences': len(reconciliation['resolutions']),
    })


def load_frozen_classifier(path, rows):
    model = load_classifier(path, rows)
    assert_segment_groups_disjoint(model.fitted_groups['valid'], segment_groups(rows))
    return model


def acceptance(report, critical, thresholds):
    cmas = report['cmas']
    scores = {
        'type_macro_f1': report['macro_f1'], 'gate_precision': report['gate']['precision'],
        'gate_recall': report['gate']['recall'], 'coverage': report['coverage'],
        'concept_f1': cmas['exact']['slot_value_micro']['f1'] if cmas['exact'] else 0,
        'attribute_f1': cmas['exact']['attribute_micro']['f1'] if cmas['exact'] else 0,
        'valid_cmas': cmas['valid_rate'], 'critical': critical['passed'] / critical['total'],
    }
    return {key: {'score': value, 'target': thresholds[key], 'passed': value is not None and value >= thresholds[key]}
            for key, value in scores.items()}


def evaluate_frozen(args):
    frozen = args.frozen / 'reference.json'
    manifest_path = args.frozen / 'manifest.json'
    output = args.frozen / 'results.json'
    manifest = read_json(manifest_path)
    protocol = protocol_hashes(args.config, args.aliases)
    if (manifest['protocol'] != protocol or manifest['reference_sha256'] != sha256(frozen)
            or manifest['validation_report_sha256'] != sha256(args.validation_report)
            or manifest['selection'] != read_json(args.validation_report)['selection']):
        raise ValueError('A referência, a implementação ou a seleção congelada mudou')
    rows = read_json(frozen)
    identity = test_identity(rows)
    if manifest['test_identity'] != identity:
        raise ValueError('A transcrição congelada mudou')
    with evaluation_slot(rows, output) as registry:
        aliases = load_aliases(args.aliases)
        targets = read_json(args.config)['targets']
        references = {name: (load_frozen_classifier(path, rows), sha256(path))
                      for name, path in (('current', args.reference_type), ('expanded', args.type_model))}
        critical = {name: critical_report(classifier) for name, (classifier, _) in references.items()}
        model_path = pinned_model_path()
        results = {}
        for name, spec in manifest['selection'].items():
            family = 'current' if name == 'current' else 'expanded'
            classifier, fingerprint = references[family]
            if fingerprint != spec['type_model_sha256']:
                raise ValueError(f'Classificador diferente do congelado: {name}')
            directory = args.reference_adapter if name in ('current', 'expanded_lora04') else (
                args.trained_runs / name / 'adapters')
            scores = evaluate_spec(directory / spec['weights'], spec, classifier, rows, aliases, model_path)
            criteria = acceptance(scores, critical[family], targets)
            results[name] = {'metrics': scores, 'criteria': criteria,
                             'decision': 'piloto' if all(row['passed'] for row in criteria.values()) else 'revisao_assistida'}
        report = {'manifest_sha256': sha256(manifest_path), 'critical': critical, 'results': results}
        save_json(registry, report)
        save_json(output, report)


@contextmanager
def evaluation_slot(rows, output):
    transcripts = sorted(json.dumps([{key: value for key, value in turn.items() if key != 'id'}
                                    for turn in dialogue['turns']], ensure_ascii=False, sort_keys=True)
                         for dialogue in review_packet(rows))
    fingerprint = digest(json.dumps(transcripts, ensure_ascii=False).encode()).hexdigest()
    EVALUATED_TESTS.mkdir(parents=True, exist_ok=True)
    registry = EVALUATED_TESTS / f'{fingerprint}.json'
    previous_registry = EVALUATED_TESTS / f'{test_identity(rows)}.json'
    with (EVALUATED_TESTS / f'{fingerprint}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or registry.exists() or previous_registry.exists():
            recorded = previous_registry if previous_registry.exists() else registry
            raise ValueError(f'A avaliação deste teste congelado já foi registrada. Registro: {recorded}')
        yield registry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit-type')
    fit.add_argument('--train', type=Path, action='append', required=True)
    fit.add_argument('--validation', type=Path, default=EXAMPLES / 'valid.jsonl')
    fit.add_argument('--type-model', type=Path, required=True)
    fit.add_argument('--report', type=Path, required=True)
    packet = commands.add_parser('blind-packet')
    packet.add_argument('--draft', type=Path, default=EXAMPLES / 'test_draft.jsonl')
    packet.add_argument('--output', type=Path, required=True)
    compare = commands.add_parser('compare-reviews')
    for name in ('packet', 'first', 'second', 'output'):
        compare.add_argument('--' + name, type=Path, required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('--validation', type=Path, default=EXAMPLES / 'valid.jsonl')
    validate.add_argument('--type-only', action='store_true')
    validate.add_argument('--batch-size', type=int, default=8)
    validate.add_argument('--paired-data', type=Path, help='Dados pareados que originaram os adaptadores')
    validate.add_argument('--report', type=Path, required=True)
    freeze = commands.add_parser('freeze')
    for name in ('packet', 'first', 'second', 'reconciled', 'alias-review', 'output'):
        freeze.add_argument('--' + name, type=Path, required=True)
    freeze.add_argument('--validation', type=Path, default=EXAMPLES / 'valid.jsonl')
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--frozen', type=Path, required=True)
    for command in (validate, evaluate):
        command.add_argument('--reference-adapter', type=Path, default=CODE_ROOT / 'artifacts/lora04/melhor')
        command.add_argument('--trained-runs', type=Path, required=command is evaluate)
    for command in (validate, freeze, evaluate):
        command.add_argument('--reference-type', type=Path, default=CODE_ROOT / 'configs/tipo_trechos_pt_referencia.json')
        command.add_argument('--type-model', type=Path, default=CODE_ROOT / 'configs/tipo_trechos_pt_v1.json')
        command.add_argument('--config', type=Path, default=CONFIG)
        command.add_argument('--aliases', type=Path, default=ALIASES)
    for command in (freeze, evaluate):
        command.add_argument('--validation-report', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'fit-type':
            if args.type_model.exists() or args.report.exists() or args.type_model.resolve() == args.report.resolve():
                raise ValueError('Informe dois caminhos livres e distintos para o classificador e o relatório')
            write_report(args.report, fit_type(args.type_model, args.train, args.validation))
        elif args.command == 'blind-packet':
            rows = read_segment_dialogues(args.draft, allow_inconclusive=True)
            write_report(args.output, review_packet(rows))
        elif args.command == 'compare-reviews':
            first = read_review(args.first, args.packet)
            second = read_review(args.second, args.packet)
            if first['reviewer_id'].strip().casefold() == second['reviewer_id'].strip().casefold():
                raise ValueError('Forneça a revisão de duas pessoas distintas')
            left, right = first['dialogues'], second['dialogues']
            write_report(args.output, {'divergences': compare_reviews(left, right),
                                       'agreement': review_agreement(left, right)})
        elif args.command == 'validate':
            if args.report.exists():
                raise ValueError('Use um novo caminho para o relatório de validação')
            write_report(args.report, validate_candidates(args))
        elif args.command == 'freeze':
            freeze_reference(args)
        else:
            evaluate_frozen(args)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
