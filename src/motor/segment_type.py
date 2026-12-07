"""Treina o classificador por trecho e compara o artefato congelado em diálogos novos."""
import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from motor.anamnese import (
    classify_dialogue,
    normalize_text,
    quality_issue,
    validate_dialogue,
)
from motor.segments import summarize_segment_types, unquoted_text
from motor.turn_type import (
    COVERAGE_TARGET,
    SPEAKERS,
    TURN_TYPES,
    TurnTypeModel,
    assert_disjoint,
    fit_weights,
    grouped_keys,
    rules_baseline,
    score_turn_types,
    segment_feature_counts,
)

DATASET = Path('examples/anamneses_trechos_pt')
CRITICAL = Path('examples/anamneses_trechos_criticos.jsonl')
REFERENCE = Path('artifacts/pt-v1/tipo.json')
EVALUATION_RUBRIC = {'id': 'avaliacao_tipo', 'itens': [{'id': 'sintoma', 'slot': 'symptom'}]}


def read_segment_dialogues(path, *, allow_inconclusive=False):
    dialogues = []
    seen = set()
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                dialogue = json.loads(line)
                validate_dialogue(dialogue)
                identifier, group = dialogue['dialogue_id'], dialogue['contrast_group']
                if identifier in seen or not isinstance(group, str) or not group.strip():
                    raise ValueError('Identificador de diálogo repetido ou grupo de contraste vazio')
                for turn in dialogue['turns']:
                    validate_spans(turn, allow_inconclusive=allow_inconclusive)
                dialogues.append(dialogue)
                seen.add(identifier)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Anotação inválida em {Path(path).name}, linha {number}: {exc}') from exc
    if not dialogues:
        raise ValueError(f'Partição vazia: {Path(path).name}')
    return dialogues


def validate_spans(turn, *, allow_inconclusive):
    text, segments = turn['text'], turn['trechos']
    known_speaker = turn['speaker'] in SPEAKERS
    if (not isinstance(text, str) or not text.strip() or (not known_speaker and not allow_inconclusive)
            or not isinstance(segments, list) or not segments):
        raise ValueError('Fala anotada precisa de texto, falante e trechos')
    last = 0
    for span in segments:
        start, end, label = span['inicio'], span['fim'], span['tipo']
        if type(start) is not int or type(end) is not int or not last <= start < end <= len(text):
            raise ValueError('Posições inválidas ou sobrepostas')
        excerpt = text[start:end]
        if text[last:start].strip() or excerpt != excerpt.strip():
            raise ValueError('Os trechos devem cobrir o texto, com espaços apenas entre trechos')
        issue = quality_issue(turn, excerpt) or not known_speaker
        if (label not in TURN_TYPES or issue) and not (allow_inconclusive and issue and label is None):
            raise ValueError('Rótulo inadequado para a qualidade do trecho')
        last = end
    if text[last:].strip():
        raise ValueError('Os trechos devem cobrir o texto integralmente')


def segment_groups(dialogues):
    return dict(grouped_keys(dialogues), contrast_groups=sorted({row['contrast_group'] for row in dialogues}))


def assert_segment_groups_disjoint(first, second):
    assert_disjoint(first, second)
    if set(first.get('contrast_groups', ())) & set(second.get('contrast_groups', ())):
        raise ValueError('Grupo de contraste compartilhado entre partições')


def validate_disjoint(*partitions):
    groups = [segment_groups(rows) for rows in partitions]
    for i, group in enumerate(groups):
        for previous in groups[:i]:
            assert_segment_groups_disjoint(previous, group)
    return groups


def iter_gold_spans(dialogues):
    for dialogue in dialogues:
        history = []
        for turn in dialogue['turns']:
            for span in turn['trechos']:
                label, speaker = span['tipo'], turn['speaker']
                if label is None:
                    continue
                text = normalize_text(turn['text'][span['inicio']:span['fim']])
                yield {'tipo': label, 'speaker': speaker, 'text': text, 'history': history[-2:]}
                history.append({'speaker': speaker, 'text': text})


def classify_for_evaluation(dialogues, model, *, inference=None):
    return [classify_dialogue(dialogue, model, lambda text, history: [], EVALUATION_RUBRIC,
                              **(inference or {}))
            for dialogue in dialogues]


def collect_turns(dialogues, predictions):
    if len(dialogues) != len(predictions):
        raise ValueError('Quantidade de diálogos preditos difere da referência')
    for dialogue, predicted in zip(dialogues, predictions):
        if (dialogue['dialogue_id'] != predicted['dialogue_id']
                or len(dialogue['turns']) != len(predicted['turns'])):
            raise ValueError('Resultado fora da ordem de diálogos')
        for expected, actual in zip(dialogue['turns'], predicted['turns']):
            if expected['id'] != actual['id']:
                raise ValueError('Resultado fora da ordem de falas')
            yield expected, actual


def gold_type(turn):
    return summarize_segment_types([span['tipo'] for span in turn['trechos']])


def student_question_metrics(turns):
    counts = Counter()
    for expected, actual in turns:
        if expected['speaker'] == 'student':
            wanted = gold_type(expected) == 'pergunta'
            # The evaluation extractor always succeeds, including a valid empty result.
            forwarded = any(segment['status_cmas'] == 'ok' for segment in actual.get('trechos', (actual,)))
            counts[(wanted, forwarded)] += 1
    tp, fn = counts[True, True], counts[True, False]
    fp, tn = counts[False, True], counts[False, False]
    return {
        'positive_turns': tp + fn, 'negative_turns': fp + tn,
        'forwarded_correctly': tp, 'missed': fn, 'forwarded_indebidamente': fp,
        'recall': tp / (tp + fn) if tp + fn else None,
        'false_rate': fp / (fp + tn) if fp + tn else None,
    }


def turn_scores(turns):
    gold = [gold_type(expected) for expected, _ in turns]
    predictions = [actual['tipo'] for _, actual in turns]
    metrics = score_turn_types(gold, predictions)
    metrics.update(
        correct=sum(expected == actual for expected, actual in zip(gold, predictions)),
        full_turn_coverage=sum(actual['status_tipo'] == 'ok' for _, actual in turns) / len(turns),
        student_questions=student_question_metrics(turns),
    )
    return metrics


def score_span_sets(turns):
    totals = Counter(dict.fromkeys(('gold_spans', 'predicted_spans', 'boundary_matches',
                                    'type_matches', 'exact_turns', 'abstained_spans'), 0))
    for expected, actual in turns:
        gold = {tuple(span[key] for key in ('inicio', 'fim', 'tipo')) for span in expected['trechos']}
        predicted = {tuple(span[key] for key in ('inicio', 'fim', 'tipo')) for span in actual['trechos']}
        gold_boundaries = {span[:2] for span in gold}
        predicted_boundaries = {span[:2] for span in predicted}
        totals.update(gold_spans=len(gold), predicted_spans=len(predicted),
                      boundary_matches=len(gold_boundaries & predicted_boundaries),
                      type_matches=len(gold & predicted), exact_turns=gold == predicted,
                      abstained_spans=sum(span[2] is None for span in predicted))
    total = totals['gold_spans'] + totals['predicted_spans']
    return {
        **totals, 'turns': len(turns),
        'boundaries_f1': 2 * totals['boundary_matches'] / total if total else None,
        'span_type_f1': 2 * totals['type_matches'] / total if total else None,
    }


def score_question_spans(turns, *, indirect_only=False):
    def offsets(spans, text):
        return {(span['inicio'], span['fim']) for span in spans
                if not indirect_only or not has_question_mark(text, span)}

    counts = Counter()
    for expected, actual in turns:
        if expected['speaker'] != 'student':
            continue
        text = expected['text']
        questions = offsets((span for span in expected['trechos'] if span['tipo'] == 'pergunta'), text)
        forwarded = offsets((span for span in actual['trechos'] if span['status_cmas'] == 'ok'), text)
        counts.update(gold=len(questions), forwarded=len(forwarded), matched=len(questions & forwarded))
    return {
        **{key: counts[key] for key in ('gold', 'forwarded', 'matched')},
        'precision': counts['matched'] / counts['forwarded'] if counts['forwarded'] else None,
        'recall': counts['matched'] / counts['gold'] if counts['gold'] else None,
    }


def select_threshold(reports):
    eligible = [cutoff for cutoff, data in reports.items() if data['coverage'] >= COVERAGE_TARGET]
    if not eligible:
        raise ValueError('Nenhum limiar atingiu a cobertura mínima na validação')

    def rank(cutoff):
        metrics = reports[cutoff]
        gate = metrics['student_questions']
        recall = gate['recall'] if gate['recall'] is not None else 0.0
        false_rate = gate['false_rate'] if gate['false_rate'] is not None else 0.0
        return recall, -false_rate, metrics['macro_f1'], metrics['coverage'], cutoff

    return max(eligible, key=rank)


def fit_segment_model(train, validation, experiment):
    train_groups, valid_groups = validate_disjoint(train, validation)
    rows = list(iter_gold_spans(train))
    weights = fit_weights(rows, features=segment_feature_counts)
    fitted = {'train': train_groups, 'valid': valid_groups}
    model = TurnTypeModel(*weights, 0.0, fitted, unit='segment', experiment=experiment)
    reports = {}
    for step in range(12, 37):
        model.threshold = step / 40
        predicted = classify_for_evaluation(validation, model)
        reports[model.threshold] = turn_scores(list(collect_turns(validation, predicted)))
    threshold = select_threshold(reports)
    model.threshold = threshold
    return model, {
        'threshold': threshold, 'validation': reports[threshold],
        'train_span_counts': dict(Counter(row['tipo'] for row in rows)),
        'validation_span_counts': dict(Counter(row['tipo'] for row in iter_gold_spans(validation))),
        'train_dialogues': len(train), 'validation_dialogues': len(validation),
    }


def score_critical(dialogues, model, *, inference=None):
    predictions = classify_for_evaluation(dialogues, model, inference=inference)
    failures = []
    for dialogue, actual_dialogue in zip(dialogues, predictions):
        cases = []
        for expected, actual in collect_turns([dialogue], [actual_dialogue]):
            keys = ('inicio', 'fim', 'tipo')
            wanted = [{key: span[key] for key in keys} for span in expected['trechos']]
            found = [{key: span[key] for key in keys} for span in actual['trechos']]
            if wanted != found or (actual['speaker'] == 'patient' and actual['atos_cmas'] is not None):
                cases.append({'turn_id': actual['id'], 'expected': wanted, 'prediction': found})
        if cases:
            failures.append({'dialogue_id': dialogue['dialogue_id'], 'case': dialogue.get('suite_case'),
                             'failures': cases})
    return {'total': len(dialogues), 'passed': len(dialogues) - len(failures), 'failures': failures}


def compare(dialogues, critical, model, reference):
    test_groups, critical_groups = validate_disjoint(dialogues, critical)
    for classifier in (reference, model):
        for fitted in classifier.fitted_groups.values():
            for held_out in (test_groups, critical_groups):
                assert_segment_groups_disjoint(fitted, held_out)
    reports = {}
    details = {}
    for label, classifier in [('reference', reference), ('rules', rules_baseline), ('candidate', model)]:
        predictions = classify_for_evaluation(dialogues, classifier)
        details[label] = predictions
        turns = list(collect_turns(dialogues, predictions))
        metrics = turn_scores(turns)
        if label == 'candidate':
            metrics['spans'] = score_span_sets(turns)
            metrics['student_question_spans'] = score_question_spans(turns)
            slices = {
                'mixed': [(gold, actual) for gold, actual in turns
                          if len({span['tipo'] for span in gold['trechos']}) > 1],
                'student_indirect_questions': [(gold, actual) for gold, actual in turns if has_indirect(gold)],
            }
            metrics['slices'] = {
                name: {'spans': score_span_sets(subset), 'student_questions': student_question_metrics(subset),
                       'student_question_spans': score_question_spans(
                           subset, indirect_only=name == 'student_indirect_questions')}
                for name, subset in slices.items()
            }
        reports[label] = metrics

    suite = score_critical(critical, model)
    proposed, previous = reports['candidate'], reports['reference']
    gate, baseline = proposed['student_questions'], previous['student_questions']
    if None in (gate['recall'], baseline['recall'], gate['false_rate'], baseline['false_rate']):
        raise ValueError('O teste precisa conter falas do estudante com e sem pergunta')
    targets = {
        'critical_suite_100_percent': suite['passed'] == suite['total'],
        'coverage_at_least_90_percent': proposed['coverage'] >= COVERAGE_TARGET,
        'turn_macro_f1_at_least_reference': proposed['macro_f1'] >= previous['macro_f1'],
        'student_question_recall_at_least_reference': gate['recall'] >= baseline['recall'],
        'student_false_question_rate_at_most_reference': gate['false_rate'] <= baseline['false_rate'],
    }
    return {
        'comparison': reports, 'critical_suite': suite, 'acceptance': targets,
        'recommend_candidate': all(targets.values()), 'threshold': model.threshold,
        'test_dialogues': len(dialogues), 'test_span_counts': dict(Counter(row['tipo'] for row in iter_gold_spans(dialogues))),
        'reference_status': 'simulada, com rótulos de autoria e sem revisão humana independente',
    }, details


def has_question_mark(text, span):
    return '?' in unquoted_text(text[span['inicio']:span['fim']])


def has_indirect(turn):
    if turn['speaker'] != 'student':
        return False
    return any(span['tipo'] == 'pergunta' and not has_question_mark(turn['text'], span) for span in turn['trechos'])


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_inputs(paths, reference, critical):
    implementation = ('segment_type.py', 'turn_type.py', 'segments.py', 'anamnese.py')
    source = Path(__file__).parent
    return {
        'dataset_sha256': {name: fingerprint(path) for name, path in paths.items()},
        'reference_sha256': fingerprint(reference), 'critical_sha256': fingerprint(critical),
        'implementation_sha256': {name: fingerprint(source / name) for name in implementation},
    }


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('fit', 'evaluate'):
        child = commands.add_parser(command)
        child.add_argument('--dataset', type=Path, default=DATASET)
        child.add_argument('--reference', type=Path, default=REFERENCE)
        child.add_argument('--critical', type=Path, default=CRITICAL)
        child.add_argument('--artifact', type=Path, required=True)
        child.add_argument('--report', type=Path, required=True)
        if command == 'evaluate':
            child.add_argument('--predictions', type=Path)
    args = parser.parse_args(argv)
    try:
        paths = {name: args.dataset / (name + '.jsonl') for name in ('train', 'valid', 'test')}
        experiment = frozen_inputs(paths, args.reference, args.critical)
        if args.command == 'fit':
            if args.artifact.exists() or args.report.exists() or args.artifact.resolve() == args.report.resolve():
                raise ValueError('Use caminhos de saída distintos e livres para artefato e relatório')
            train, valid = (read_segment_dialogues(paths[name]) for name in ('train', 'valid'))
            model, report = fit_segment_model(train, valid, experiment)
            model.save(args.artifact)
        else:
            reference = TurnTypeModel.load(args.reference)
            model = TurnTypeModel.load(args.artifact)
            if reference.unit != 'turn' or model.unit != 'segment' or model.experiment != experiment:
                raise ValueError('Os artefatos, os dados e o código precisam corresponder ao experimento congelado')
            test = read_segment_dialogues(paths['test'])
            critical = read_segment_dialogues(args.critical, allow_inconclusive=True)
            report, details = compare(test, critical, model, reference)
            if args.predictions:
                write_report(args.predictions, details)
        report.update(experiment=experiment, artifact_sha256=fingerprint(args.artifact))
        write_report(args.report, report)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Erro: {exc}\n')
    print(f'Relatório salvo em {args.report}')


if __name__ == '__main__':
    main()
