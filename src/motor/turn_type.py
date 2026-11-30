"""Train and evaluate the Portuguese dialogue-act classifier without MLX."""
import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path

from motor.data import write_jsonl
from motor.model import parse_output

TURN_TYPES = ('pergunta', 'resposta', 'relato_espontaneo', 'outra_fala')
SPEAKERS = ('student', 'patient')
ABSTENTION = 'inconclusivo'
COVERAGE_TARGET = 0.90
F1_TARGET = 0.80
MIN_CONFIDENCE = 0.30
FORMAT_VERSION = 1
SEGMENT_FORMAT_VERSION = 2
WORDS = re.compile(r'[^\W_]+', re.UNICODE)
QUESTION_START = re.compile(
    r'^(?:e )?(?:como|quando|onde|qual|quais|quanto|quanta|quantos|quantas|'
    r'por que|há quanto|faz quanto|faz tempo|me (?:conta|conte|diga)|'
    r'conte|descreva|diga|(?:você )?pode (?:contar|dizer|descrever))(?:\b|$)'
)
GREETING = re.compile(
    r'^(?:oi|olá|bom dia|boa tarde|boa noite|tchau|até logo|obrigad[oa]|'
    r'com licença|por nada)\b'
)
ACKNOWLEDGMENT = re.compile(
    r'^(?:ah,? )?(?:está bem|tá bom|tudo bem|entendi|certo|sem problema)[.!]?$'
)
ADDITIONAL_INFO = re.compile(
    r'^(?:ah,? (?:e )?|aliás|outra coisa|também|e )|\b(?:esqueci|lembrei|aproveito)\b'
)
REQUEST_START = re.compile(
    r'^(?:e\s+|agora[,\s]+|então[,\s]+)?(?:por favor[,\s]+)?(?:'
    r'(?:você\s+)?(?:pode|consegue|poderia)\s+(?:me\s+)?(?:contar|dizer|descrever|explicar|falar)|'
    r'(?:me\s+)?(?:conta|conte|diga|descreve|descreva|explica|explique|fala|fale|mostra|mostre)|'
    r'(?:queria|gostaria de|quero|posso)\s+(?:saber|entender|perguntar)\s+'
    r'(?:se|quando|como|onde|quem|por que|o que|qual|quais))\b'
)
TOPIC_SHIFT = re.compile(
    r'\b(?:aliás|outra coisa|por falar nisso|a propósito|mudando de assunto|'
    r'(?:me )?lembrei|antes que eu esqueça|aproveitando)\b'
)
ANSWER_START = re.compile(
    r'^(?:sim|não|foi|faz|desde|só|nenhum(?:a)?|ontem|hoje|\d+)\b'
)
TEMPORAL_CLAUSE = re.compile(r'^(?:quando|se|depois que|assim que)\b[^,.!?]*,')
CLINICAL_REPORT = re.compile(r'\b(?:toss\w*|febr\w*|chiad\w*|respir\w*|rouqu\w*|rouc\w*|'
                             r'nariz|garganta|peito|voz|coriza|catarro|fôlego|falta de ar|sem ar)\b')
REPORTED_SPEECH = re.compile(r'\b(?:comentou|contou|disse|falou|perguntou|explicou)\b')
CONTEXT_STOP = frozenset(('como', 'sobre', 'quanto', 'quando', 'porque', 'você', 'aquele', 'mais'))


def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def question_shape(text):
    return '?' in text or QUESTION_START.match(normalize_text(text)) is not None


def rules_baseline(text, speaker, history):
    if question_shape(text):
        return 'pergunta'
    if GREETING.match(normalize_text(text)):
        return 'outra_fala'
    if history and history[-1]['speaker'] != speaker and question_shape(history[-1]['text']):
        return 'resposta'
    return 'relato_espontaneo' if speaker == 'patient' else 'outra_fala'


def read_dialogues(path):
    dialogues = []
    seen = set()
    with Path(path).open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                dialogue = json.loads(line)
                dialogue_id, turns = dialogue['dialogue_id'], dialogue['turns']
                if not isinstance(dialogue_id, str) or not dialogue_id.strip() or dialogue_id in seen:
                    raise ValueError('identificador de diálogo vazio ou repetido')
                if not isinstance(turns, list) or not turns:
                    raise ValueError('lista de falas esperada')
                seen_ids = set()
                for turn in turns:
                    turn_id = turn['id']
                    if not isinstance(turn_id, str) or not turn_id.strip() or turn_id in seen_ids:
                        raise ValueError('identificador de fala vazio ou repetido')
                    seen_ids.add(turn_id)
                    if turn['speaker'] not in SPEAKERS or turn['tipo'] not in TURN_TYPES:
                        raise ValueError('falante ou tipo fora do vocabulário')
                    if not isinstance(turn['text'], str) or not turn['text'].strip():
                        raise ValueError('texto da fala vazio')
                    acts = parse_output(json.dumps(turn['acts']))
                    if acts and (turn['speaker'], turn['tipo']) != ('student', 'pergunta'):
                        raise ValueError('CMAS esperado somente nas perguntas do estudante')
                dialogues.append(dialogue)
                seen.add(dialogue_id)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'Dados de anotação inválidos na linha {line_number}: {exc}') from exc
    if not dialogues:
        raise ValueError('partição sem diálogos')
    return dialogues


def iter_examples(dialogues):
    for dialogue in dialogues:
        history = []
        for turn in dialogue['turns']:
            yield {'dialogue_id': dialogue['dialogue_id'], 'group_id': dialogue['dialogue_id'],
                   'uid': turn['id'], 'text': turn['text'],
                   'speaker': turn['speaker'], 'tipo': turn['tipo'], 'acts': turn['acts'],
                   'history': history[-2:], 'language': 'pt'}
            history.append({'speaker': turn['speaker'], 'text': turn['text']})


def iter_cmas_rows(dialogues):
    for example in iter_examples(dialogues):
        if example['speaker'] == 'student':
            yield example


def grouped_keys(dialogues):
    ids = sorted(dialogue['dialogue_id'] for dialogue in dialogues)
    digests = []
    for dialogue in dialogues:
        ordered_text = [(t['speaker'], normalize_text(t['text'])) for t in dialogue['turns']]
        encoded = json.dumps(ordered_text, ensure_ascii=False).encode('utf-8')
        digests.append(sha256(encoded).hexdigest())
    return {'ids': ids, 'digests': sorted(digests)}


def assert_disjoint(left, right):
    if set(left['ids']) & set(right['ids']) or set(left['digests']) & set(right['digests']):
        raise ValueError('Diálogo repetido entre partições')


def feature_counts(text, speaker, history):
    text = normalize_text(text)
    words = WORDS.findall(text)
    counts = Counter(f'w:{word}' for word in words)
    counts.update(f'w:{left} {right}' for left, right in zip(words, words[1:]))
    for word in words:
        for n in (3, 4, 5):
            bounded = f'^{word}$'
            counts.update(f'c:{bounded[i:i + n]}' for i in range(len(bounded) - n + 1))
    counts[f'speaker:{speaker}'] = 1
    counts[f'{speaker}:question-shape:{question_shape(text)}'] = 1
    if '?' in text:
        counts['question-mark'] = 1
    if GREETING.match(text):
        counts['greeting'] = 1
    if ACKNOWLEDGMENT.fullmatch(text):
        counts['acknowledgment'] = 1
    if ADDITIONAL_INFO.search(text):
        counts['additional-info'] = 1
    for distance, turn in enumerate(reversed(history[-2:]), 1):
        previous_speaker = turn['speaker']
        previous_shape = question_shape(turn['text'])
        counts[f'{speaker}:prev:{distance}:{previous_speaker}:{previous_shape}'] = 1
        if distance == 1 and previous_speaker != speaker and previous_shape:
            counts['direct-answer-context'] = 1
        counts.update(f'prev:{word}' for word in WORDS.findall(normalize_text(turn['text'])))
    return counts


def segment_question_shape(text):
    return ('?' in text or REQUEST_START.match(text) is not None
            or (QUESTION_START.match(text) is not None and TEMPORAL_CLAUSE.match(text) is None))


def segment_feature_counts(text, speaker, history):
    from motor.segments import unquoted_text

    current = normalize_text(unquoted_text(text))
    active_mark = '?' in current
    active_history = [dict(turn, text=unquoted_text(turn['text'])) for turn in history[-2:]]
    counts = feature_counts(text, speaker, active_history)
    request = REQUEST_START.match(current) is not None
    shape = segment_question_shape(current)
    counts.pop(f'{speaker}:question-shape:{question_shape(text)}', None)
    counts[f'{speaker}:question-shape:{shape}'] = 1
    counts.pop('question-mark', None)
    if active_mark:
        counts['question-mark'] = 1
    if request:
        counts['request-shape'] = 1
    if '?' in text and not active_mark:
        counts['quoted-question'] = 1
    if TOPIC_SHIFT.search(current):
        counts['topic-shift'] = 1
    if ANSWER_START.match(current):
        counts['answer-shape'] = 1
        if len(WORDS.findall(current)) <= 4:
            counts['short-answer-shape'] = 1
    counts.pop('direct-answer-context', None)
    has_request_context = False
    if active_history:
        previous = active_history[-1]
        previous_text = normalize_text(previous['text'])
        if previous['speaker'] == speaker:
            counts['same-speaker-context'] = 1
        has_request_context = previous['speaker'] != speaker and segment_question_shape(previous_text)
        if has_request_context:
            counts['direct-answer-context'] = 1
            current_words, previous_words = (set(WORDS.findall(value)) for value in (current, previous_text))
            shared = {word for word in current_words & previous_words if len(word) >= 4} - CONTEXT_STOP
            if shared:
                counts['repeats-question-topic'] = 1
    if speaker == 'patient' and not active_mark and not request:
        attributed = REPORTED_SPEECH.search(current) is not None
        # A cited question cannot make this a request, but its topic can make this a clinical report.
        topic_text = normalize_text(text) if attributed else current
        if CLINICAL_REPORT.search(topic_text):
            counts['clinical-report'] = 1
            if not has_request_context:
                counts['unprompted-clinical-report'] = 1
        if attributed:
            counts['reported-speech'] = 1
    return counts


def tfidf(counts, idf):
    weights = {}
    for term, count in counts.items():
        if term in idf:
            weight = (1 + math.log(count)) * idf[term]
            if term.startswith('prev:'):
                weight *= 0.35
            elif term in ('question-mark', 'direct-answer-context', 'request-shape', 'quoted-question', 'topic-shift',
                          'unprompted-clinical-report', 'reported-speech'):
                weight *= 4
            elif not term.startswith(('w:', 'c:')):
                weight *= 2.5
            weights[term] = weight
    norm = math.sqrt(sum(weight * weight for weight in weights.values()))
    return {term: weight / norm for term, weight in weights.items()}


def softmax(logits):
    highest = max(logits)
    weights = [math.exp(score - highest) for score in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


class TurnTypeModel:
    """Immutable learned weights for local inference with the standard library."""

    def __init__(self, idf, coefficients, intercept, threshold, fitted_groups, *, unit='turn', experiment=None):
        self.idf = idf
        self.coefficients = coefficients
        self.intercept = intercept
        self.threshold = threshold
        self.fitted_groups = fitted_groups
        self.unit = unit
        self.experiment = experiment

    def predict_with_score(self, text, speaker, history):
        if (not isinstance(text, str) or not text.strip() or speaker not in SPEAKERS):
            return None, 0.0
        logits = list(self.intercept)
        features = segment_feature_counts if self.unit == 'segment' else feature_counts
        for term, value in tfidf(features(text, speaker, history), self.idf).items():
            for index, weight in enumerate(self.coefficients[term]):
                logits[index] += value * weight
        probabilities = softmax(logits)
        index = max(range(len(TURN_TYPES)), key=probabilities.__getitem__)
        return TURN_TYPES[index], probabilities[index]

    def __call__(self, text, speaker, history):
        label, score = self.predict_with_score(text, speaker, history)
        return label if score >= self.threshold else None

    def save(self, path):
        artifact = {
            'format_version': FORMAT_VERSION, 'labels': TURN_TYPES, 'idf': self.idf,
            'coefficients': self.coefficients, 'intercept': self.intercept,
            'threshold': self.threshold, 'fitted_groups': self.fitted_groups,
        }
        if self.unit == 'segment':
            artifact.update(format_version=SEGMENT_FORMAT_VERSION, unit=self.unit, experiment=self.experiment)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(artifact, stream, ensure_ascii=False, allow_nan=False)
            stream.write('\n')

    @classmethod
    def load(cls, path):
        artifact = json.loads(Path(path).read_text(encoding='utf-8'))
        version = artifact.get('format_version')
        if version not in (FORMAT_VERSION, SEGMENT_FORMAT_VERSION) or artifact.get('labels') != list(TURN_TYPES):
            raise ValueError('Versão ou rótulos do classificador incompatíveis')
        if version == SEGMENT_FORMAT_VERSION and artifact.get('unit') != 'segment':
            raise ValueError('Unidade do classificador incompatível')
        idf, coefficients = artifact['idf'], artifact['coefficients']
        intercept, threshold = artifact['intercept'], artifact['threshold']
        if (idf.keys() != coefficients.keys() or len(intercept) != len(TURN_TYPES)
                or not 0 <= threshold <= 1
                or any(len(row) != len(TURN_TYPES) for row in coefficients.values())):
            raise ValueError('Pesos do classificador incompatíveis')
        unit = 'segment' if version == SEGMENT_FORMAT_VERSION else 'turn'
        return cls(idf, coefficients, intercept, threshold, artifact['fitted_groups'],
                   unit=unit, experiment=artifact.get('experiment') if unit == 'segment' else None)


def score_turn_types(gold, predictions):
    if len(gold) != len(predictions) or not gold:
        raise ValueError('Métricas exigem a mesma quantidade positiva de alvos e predições')
    columns = (*TURN_TYPES, ABSTENTION)
    confusion = {label: dict.fromkeys(columns, 0) for label in TURN_TYPES}
    for expected, predicted in zip(gold, predictions):
        confusion[expected][predicted if predicted is not None else ABSTENTION] += 1
    per_type = {}
    for label in TURN_TYPES:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(row[label] for row in confusion.values())
        per_type[label] = {
            'support': support, 'precision': tp / predicted if predicted else 0.0,
            'recall': tp / support if support else 0.0,
            'f1': 2 * tp / (support + predicted) if support + predicted else 0.0,
        }
    return {'n': len(gold), 'coverage': sum(pred is not None for pred in predictions) / len(gold),
            'macro_f1': sum(detail['f1'] for detail in per_type.values()) / len(TURN_TYPES),
            'confusion': confusion, 'per_type': per_type}


def fit_weights(rows, features=feature_counts):
    import numpy as np

    documents = [features(row['text'], row['speaker'], row['history']) for row in rows]
    document_frequency = Counter(term for document in documents for term in document)
    idf = {term: math.log((1 + len(rows)) / (1 + count)) + 1
           for term, count in sorted(document_frequency.items()) if count >= 2}
    indices = {term: index for index, term in enumerate(idf)}
    design = np.zeros((len(rows), len(idf)))
    for index, document in enumerate(documents):
        for term, value in tfidf(document, idf).items():
            design[index, indices[term]] = value
    labels = [row['tipo'] for row in rows]
    support = Counter(labels)
    if support.keys() != set(TURN_TYPES):
        raise ValueError('O treino deve conter exemplos dos quatro tipos')
    targets = np.eye(len(TURN_TYPES))[[TURN_TYPES.index(label) for label in labels]]
    weights = np.array([1 / (len(TURN_TYPES) * support[label]) for label in labels])
    coefficients = np.zeros((len(idf), len(TURN_TYPES)))
    intercept = np.zeros(len(TURN_TYPES))
    # Full-batch gradient descent on balanced multinomial log loss with L2 regularization.
    for _ in range(300):
        logits = design @ coefficients + intercept
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = scores / scores.sum(axis=1, keepdims=True)
        errors = (probabilities - targets) * weights[:, None]
        coefficients -= design.T @ errors + 0.02 * coefficients
        intercept -= errors.sum(axis=0)
    return idf, dict(zip(idf, coefficients.tolist())), intercept.tolist()


def scores_for_rows(rows, classifier):
    gold = [row['tipo'] for row in rows]
    predictions = [classifier(row['text'], row['speaker'], row['history']) for row in rows]
    return score_turn_types(gold, predictions)


def fit_turn_types(train, validation):
    train_groups, validation_groups = grouped_keys(train), grouped_keys(validation)
    assert_disjoint(train_groups, validation_groups)
    train_rows, valid_rows = list(iter_examples(train)), list(iter_examples(validation))
    idf, coefficients, intercept = fit_weights(train_rows)
    fitted_groups = {'train': train_groups, 'valid': validation_groups}
    provisional = TurnTypeModel(idf, coefficients, intercept, 0.0, fitted_groups)
    validation_scores = [
        provisional.predict_with_score(row['text'], row['speaker'], row['history'])
        for row in valid_rows
    ]
    gold = [row['tipo'] for row in valid_rows]
    candidates = []
    for step in range(12, 37):
        threshold = step / 40
        metrics = score_turn_types(gold, [label if score >= threshold else None
                                          for label, score in validation_scores])
        if metrics['coverage'] >= COVERAGE_TARGET:
            candidates.append((metrics['macro_f1'], metrics['coverage'], threshold))
    # On a tie, keep coverage and reject weaker predictions outside the validation set.
    threshold = max(candidates)[2] if candidates else MIN_CONFIDENCE
    model = TurnTypeModel(idf, coefficients, intercept, threshold, fitted_groups)
    report = {'threshold': model.threshold, 'fit': {
        split: {'classifier': scores_for_rows(rows, model), 'rules': scores_for_rows(rows, rules_baseline)}
        for split, rows in (('train', train_rows), ('validation', valid_rows))
    }}
    return model, report


def evaluate_turn_types(model, test):
    if model.unit != 'turn':
        raise ValueError('Use motor.segment_type para avaliar o classificador por trecho')
    test_groups = grouped_keys(test)
    for used in model.fitted_groups.values():
        assert_disjoint(used, test_groups)
    rows = list(iter_examples(test))
    classifier = scores_for_rows(rows, model)
    rules = scores_for_rows(rows, rules_baseline)
    return {
        'threshold': model.threshold, 'dialogues': len(test), 'classifier': classifier, 'rules': rules,
        'meets_targets': (classifier['coverage'] >= COVERAGE_TARGET
                          and classifier['macro_f1'] >= F1_TARGET
                          and classifier['macro_f1'] > rules['macro_f1']),
    }


def write_report(report, path):
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('fit', 'evaluate', 'cmas-rows'):
        child = commands.add_parser(command)
        child.add_argument('--dataset', type=Path, default=Path('examples/anamneses_pt'))
        child.add_argument('--output', type=Path, required=command == 'cmas-rows')
        if command != 'cmas-rows':
            child.add_argument('--artifact', type=Path, required=True)
        if command != 'fit':
            child.add_argument('--split', choices=('test',) if command == 'evaluate'
                               else ('train', 'valid', 'test'), default='test')
    args = parser.parse_args(argv)
    if args.command == 'fit':
        train_path, valid_path = (args.dataset / f'{split}.jsonl' for split in ('train', 'valid'))
        model, report = fit_turn_types(read_dialogues(train_path), read_dialogues(valid_path))
        model.save(args.artifact)
        report['dataset_sha256'] = {path.stem: sha256(path.read_bytes()).hexdigest()
                                    for path in (train_path, valid_path)}
    else:
        path = args.dataset / f'{args.split}.jsonl'
        dialogues = read_dialogues(path)
        if args.command == 'cmas-rows':
            write_jsonl(args.output, iter_cmas_rows(dialogues))
            return
        report = evaluate_turn_types(TurnTypeModel.load(args.artifact), dialogues)
        report['dataset_sha256'] = sha256(path.read_bytes()).hexdigest()
    report['artifact_sha256'] = sha256(args.artifact.read_bytes()).hexdigest()
    write_report(report, args.output)


if __name__ == '__main__':
    main()
