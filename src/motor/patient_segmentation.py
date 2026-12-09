"""Experimental learned joins between adjacent patient clauses.

Keep the original primitive segments in the conversational history. This model
only proposes output offsets for patient turns. The caller retains control of
speech types, source quality, student routing, and CMAS extraction.
"""

import json
import math
import re
import unicodedata
from collections import Counter, deque
from pathlib import Path

from motor.cmas_concept_grounding import (
    SYMPTOM_SLOTS,
    mentioned_values,
    spontaneous_report,
)
from motor.segments import split_segments, unquoted_text
from motor.turn_type import segment_question_shape

FORMAT_VERSION = 1
WORDS = re.compile(r'[^\W_]+')
TRANSCRIPTION_FAILURE = re.compile(r'\[\s*(?:inaudivel|interrompid[ao])\b')
CONTINUATION = re.compile(
    r'^(?:e(?: ai| entao)?|porque|por isso|ou seja|quer dizer|ate|so|logo|'
    r'no mesmo|nos mesmos|na mesma|naquele|ness[ea]|dessa|assim|em seguida|depois|antes)\b'
)
INTRODUCTION = re.compile(
    r'^(?:e )?(?:tambem|alias|a proposito|por falar|outra coisa|alem disso|mudando|'
    r'queria falar|quero falar|lembrei|aproveitando|observei|notei|percebi|reparei)\b'
)
DEPENDENT = re.compile(r'^(?:isso|aquilo|aquele|essa|esse|eles?|elas?|d[ea]l[ea]|diss[oa]|que)\b')
NUMBER = r'(?:\d+(?:[,.]\d+)?|meia|meio|um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|quinze|vinte|trinta|quarenta|cinquenta|sessenta)'
UNITS = r'(?:segundos?|minutos?|horas?|dias?|semanas?|mes(?:es)?|anos?)'
TIME_PERIOD = r'(?:hoje|ontem|anteontem|madrugada|amanhecer|noite|manha|tarde|almoco|jantar|segunda|terca|quarta|quinta|sexta|sabado|domingo|inicio|fim)'
COMMON = frozenset(
    ['isso', 'esse', 'essa', 'aquilo', 'aquele', 'aquela', 'suas', 'meus', 'minha', 'voce', 'mais', 'muito', 'pouco', 'mesmo', 'onde', 'quando', 'quanto', 'qual', 'foi', 'porque', 'queria', 'agora', 'entao', 'antes', 'depois', 'durante', 'hora', 'momento', 'dia', 'vezes', 'lado', 'parte', 'achei', 'ficou', 'estava', 'sentir', 'sente', 'senti', 'sentiu', 'sente', 'tinha', 'desde', 'comecou', 'aparece', 'apareceu', 'ainda', 'deste', 'desta', 'toda', 'todo', 'nossa']
)
QUESTION_PATTERNS = {
    'onset': r'\b(?:desde quando|desde que (?:dia|mes|ano|epoca)|de quando .*? p?ra ca|faz quanto tempo que|ha quanto tempo que)\b',
    'duration': r'\b(?:quanto tempo|quanto dur|qual a duracao|por quant[oa]s? (?:horas?|minutos?|dias?|semanas?|segundos?)|'
                r'demorou quanto|levou quanto)\b',
    'when': r'\b(?:quando|em que (?:dia|hora|horario|momento|epoca|periodo)|a que horas?|que horas?|qual dia)\b',
    'location': r'\b(?:onde|qual (?:parte|ponto|lado|regiao)|que (?:parte|ponto|lugar|lado|regiao)|de que lado)\b',
    'frequency': r'\b(?:frequencia|quant[oa]s? (?:vezes|dias)|quantidade de vezes|costuma (?:aparecer|ocorrer|comecar))\b',
    'manner': r'\b(?:como|descr\w*|que tipo|qual a sensacao|o que sentiu|o que aconteceu|que sensacao)\b',
    'cause': r'\b(?:por que|motivo|causa|desencade\w*|pior\w*|melhor\w*|provoc\w*|alivi\w*)\b',
    'impact': r'\b(?:atrapalh\w*|interfer\w*|imped\w*|dificult\w*|afet\w*)\b',
}
ANSWER_PATTERNS = {
    'onset': r'\b(?:desde|a partir de|comecou|comecei|faz|ha|p?ra ca)\b',
    'duration': rf'\b(?:{NUMBER}\s+(?:e (?:meia|meio)\s+)?{UNITS}|durou|durava|demorou|levou|ate passar|ate voltar)\b',
    'when': rf'\b(?:{TIME_PERIOD}|as \d|\d\s*[:h]\s*\d)\b',
    'location': r'\b(?:lado|parte|direit\w*|esquerd\w*|embaixo|em cima|atras|na frente|abaixo|acima|perto|'
                r'por dentro|por fora|ao redor|no meio|na ponta|borda|na base|no fundo)\b',
    'frequency': r'\b(?:vez(?:es)?|por dia|por semana|por mes|todos os dias|todo dia|sempre|nunca|costum\w*)\b',
    'manner': r'\b(?:parec\w*|como se|tipo|sensacao|diferent\w*|forte|fraco|leve)\b',
    'cause': r'\b(?:porque|pois|por causa|depois de|quando|sempre que|se|ao|melhor\w*|pior\w*)\b',
    'impact': QUESTION_PATTERNS['impact'],
}
QUESTION_PATTERNS = {name: re.compile(expression) for name, expression in QUESTION_PATTERNS.items()}
ANSWER_PATTERNS = {name: re.compile(expression) for name, expression in ANSWER_PATTERNS.items()}


def plain(text):
    visible = unicodedata.normalize('NFKD', unquoted_text(text).casefold())
    return ' '.join(''.join(ch for ch in visible if not unicodedata.combining(ch)).split())


def eligible_boundary(text, left, right):
    if left[1] > right[0] or text[left[1]:right[0]].strip():
        return False
    for start, end in (left, right):
        fragment = plain(text[start:end])
        if not fragment or '?' in fragment or TRANSCRIPTION_FAILURE.search(fragment):
            return False
    return True


def apply_boundary_decisions(text, spans, join):
    spans, join = list(spans), list(join)
    if len(join) != max(0, len(spans) - 1):
        raise ValueError('As decisões devem corresponder aos limites dos trechos')
    if not spans:
        return []
    output = [spans[0]]
    for index, (decision, current) in enumerate(zip(join, spans[1:], strict=True)):
        if decision and eligible_boundary(text, spans[index], current):
            output[-1] = output[-1][0], current[1]
        else:
            output.append(current)
    return output


def candidate_fields(text, spans, index, student):
    left, right = spans[index:index + 2]
    return {
        'question': student,
        'first': text[slice(*left)],
        'second': text[slice(*right)],
        'previous_boundary': index > 0,
        'following_boundary': index + 2 < len(spans),
    }


def terms(terminology):
    return [(word, label) for (slot, word), label in terminology.items() if slot in SYMPTOM_SLOTS]


def content_words(text):
    return {word[:5] for word in WORDS.findall(text) if len(word) >= 4 and word not in COMMON}


def cue_keys(patterns, text):
    keys = {name for name, pattern in patterns.items() if pattern.search(text)}
    if patterns is QUESTION_PATTERNS:
        if keys & {'onset', 'duration'}:
            keys.discard('when')
        if 'onset' in keys:
            keys.discard('duration')
    return keys


def features(row, classifier, vocabulary):
    raw = [row['question'], row['first'], row['second']]
    question, first, second = (plain(text) for text in raw)
    left_words, right_words = WORDS.findall(first), WORDS.findall(second)
    content = [content_words(text) for text in (question, first, second)]
    concepts = [mentioned_values(unquoted_text(text).casefold(), vocabulary) for text in raw]
    cues_question = cue_keys(QUESTION_PATTERNS, question)
    cues_first, cues_second = (cue_keys(ANSWER_PATTERNS, text) for text in (first, second))
    question_shaped = segment_question_shape(question)
    result = {
        'context:question': question_shaped,
        'context:no_student': not question,
        'context:multi_request': bool(re.search(r'\be (?:como|onde|qual|quanto|quando|o que|se)\b', question)),
        'position:early': not row.get('previous_boundary', False),
        'position:has_more': row.get('following_boundary', False),
        'shape:left_short': len(left_words) <= 5,
        'shape:left_very_short': len(left_words) <= 2,
        'shape:right_short': len(right_words) <= 5,
        'shape:right_very_short': len(right_words) <= 2,
        'shape:right_long': len(right_words) >= 11,
        'shape:continuation': bool(CONTINUATION.match(second)),
        'shape:introduction': bool(INTRODUCTION.match(second)),
        'shape:dependent': bool(DEPENDENT.match(second)),
        'shape:starts_number': bool(re.match(NUMBER + r'\b', second)),
        'shape:both_declarative': raw[1].rstrip().endswith('.') and raw[2].rstrip().endswith('.'),
        'attribute:both_answer': bool(cues_question & cues_first) and bool(cues_question & cues_second),
        'attribute:only_second_answers': bool(cues_question & cues_second) and not bool(cues_question & cues_first),
        'attribute:only_first_answers': bool(cues_question & cues_first) and not bool(cues_question & cues_second),
        'attribute:second_adds_unasked': bool(cues_second - cues_question),
        'attribute:same_answer_cue': bool(cues_first & cues_second),
        'concept:second_adds_unmentioned': bool(concepts[2] - concepts[1] - concepts[0]),
        'concept:second_mentions': bool(concepts[2]),
    }
    for name in QUESTION_PATTERNS:
        result[f'attribute:{name}_first'] = name in cues_question and name in cues_first
        result[f'attribute:{name}_second'] = name in cues_question and name in cues_second
        result[f'attribute:{name}_request'] = name in cues_question
    for label, a, b in (('question_first', 0, 1), ('question_second', 0, 2), ('first_second', 1, 2)):
        overlap = content[a] & content[b]
        result[f'lexical:{label}'] = len(overlap) / max(1, min(len(content[a]), len(content[b])))
        result[f'concept:{label}_both'] = bool(concepts[a] and concepts[b])
        result[f'concept:{label}_agree'] = bool(concepts[a] & concepts[b])
        result[f'concept:{label}_disagree'] = bool(concepts[a] and concepts[b] and not concepts[a] & concepts[b])

    history = [{'speaker': 'student', 'text': raw[0]}] if question else []
    for name, utterance, context in (
        ('left', raw[1], history),
        ('right', raw[2], [*history, {'speaker': 'patient', 'text': raw[1]}]),
        ('combined', f'{raw[1]} {raw[2]}', history),
    ):
        label, confidence = classifier.predict_with_score(utterance, 'patient', context)
        result[f'type:{name}:{label}'] = 1
        result[f'type:{name}:{label}:confidence'] = confidence
    for name, words in (('left', left_words), ('right', right_words)):
        for size in (1, 2, 3):
            if len(words) >= size:
                result[f'phrase:{name}:initial:{" ".join(words[:size])}'] = 1
        phrase = ' '.join(words[:4])[:28]
        for start in range(max(0, len(phrase) - 3)):
            result[f'char:{name}:{phrase[start:start + 4]}'] = 1
        for word in content_words(' '.join(words)):
            result[f'word:{name}:{word}'] = 1
    return result


class PatientBoundaryModel:
    def __init__(self, weights, intercept, threshold, provenance):
        self.weights = weights
        self.intercept = intercept
        self.threshold = threshold
        self.provenance = provenance

    def probability(self, row):
        score = self.intercept + sum(self.weights.get(name, 0) * value for name, value in row.items())
        return 1 / (1 + math.exp(-max(-30, min(30, score))))

    def segment(self, text, spans, student, classifier, vocabulary):
        decisions = []
        for index, (left, right) in enumerate(zip(spans, spans[1:])):
            allowed = eligible_boundary(text, left, right)
            decisions.append(allowed and self.probability(features(
                candidate_fields(text, spans, index, student), classifier, vocabulary)) >= self.threshold)
        return apply_boundary_decisions(text, spans, decisions)

    def save(self, path):
        artifact = {'version': FORMAT_VERSION, 'weights': self.weights, 'intercept': self.intercept,
                    'threshold': self.threshold, 'provenance': self.provenance}
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(artifact, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write('\n')

    @classmethod
    def load(cls, path):
        record = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(record, dict) or record.get('version') != FORMAT_VERSION:
            raise ValueError('Versão inválida do segmentador do paciente')
        weights, threshold, intercept = record['weights'], record['threshold'], record['intercept']
        if (not isinstance(weights, dict) or not weights or not 0 < threshold < 1 or not math.isfinite(intercept)
                or not all(name and math.isfinite(value) for name, value in weights.items())
                or not isinstance(record['provenance'], dict)):
            raise ValueError('Pesos inválidos do segmentador do paciente')
        return cls(weights, intercept, threshold, record['provenance'])


def fit(rows, targets, sample_weights, *, threshold=.55, penalty=.06, lexical=True, provenance=None):
    import numpy as np

    if len(set(targets)) != 2 or len(rows) != len(targets) or len(rows) != len(sample_weights):
        raise ValueError('O treino exige exemplos pareados com ambos os resultados e seus pesos')
    frequency = Counter(name for row in rows for name, value in row.items() if value)
    columns = {name: index for index, name in enumerate(sorted(
        name for name, count in frequency.items() if count >= 2 and (
            lexical or not name.startswith(('phrase:', 'char:', 'word:'))
        )
    ))}
    design = np.zeros((len(rows), len(columns)))
    for index, sample in enumerate(rows):
        for name, value in sample.items():
            if name in columns:
                design[index, columns[name]] = value
    scale = np.maximum(design.std(axis=0), .30)
    center = design.mean(axis=0)
    normalized = (design - center) / scale
    y = np.asarray(targets, dtype=float)
    weights = np.asarray(sample_weights, dtype=float)
    weights /= weights.sum()
    coefficients = np.zeros(len(columns))
    intercept = 0.
    for _ in range(350):
        score = np.clip(normalized @ coefficients + intercept, -30, 30)
        residual = (1 / (1 + np.exp(-score)) - y) * weights
        coefficients -= .18 * (normalized.T @ residual + penalty * coefficients)
        intercept -= .18 * residual.sum()
    coefficients /= scale
    intercept -= center @ coefficients
    return PatientBoundaryModel(dict(zip(columns, coefficients.tolist(), strict=True)), float(intercept),
                                threshold, provenance or {})


def make_patient_resegmenter(model, terminology, *, keep_report_merges=False):
    """Return a patient-only callback for use after updating primitive history."""
    from motor.anamnese import (
        classify_turn,
        context_unit,
        evidence_span,
        merge_patient_reports,
    )

    vocabulary = terms(terminology)

    def resegment(turn, elementary_segments, previous_turns, type_model, *, primitive_history=None):
        if turn['speaker'] != 'patient' or not elementary_segments or context_unit(turn) is None:
            return elementary_segments

        previous_student = next((row['text'] for row in reversed(previous_turns)
                                 if row['speaker'] == 'student'), '')
        spans = [(row['inicio'], row['fim']) for row in elementary_segments]
        selected = model.segment(turn['text'], spans, previous_student, type_model, vocabulary)
        if selected == spans:
            return merge_patient_reports(turn, elementary_segments) if keep_report_merges else elementary_segments

        history = deque(primitive_history or (), maxlen=2)
        if primitive_history is None:
            for previous in previous_turns:
                for start, end in split_segments(previous['text']):
                    if unit := context_unit({**previous, 'text': previous['text'][start:end]}):
                        history.append(unit)
        output, index = [], 0
        for start, end in selected:
            elementary = elementary_segments[index]
            if elementary['fim'] == end:
                output.append(elementary)
            else:
                fragment = {**turn, 'text': turn['text'][start:end]}
                result = classify_turn(fragment, list(history), type_model, lambda *_: [])
                if (result['motivos'] in ([], ['baixa_confianca_tipo']) and spontaneous_report(
                        fragment['text'], list(history), result['tipo'], terminology)):
                    result.update(tipo='relato_espontaneo', status_tipo='ok', motivos=[])
                result.pop('id')
                result.pop('speaker')
                output.append({**evidence_span(turn, start, end), **result})
            while index < len(elementary_segments) and elementary_segments[index]['fim'] <= end:
                if unit := context_unit({**turn, 'text': elementary_segments[index]['text']}):
                    history.append(unit)
                index += 1
        return merge_patient_reports(turn, output) if keep_report_merges else output

    return resegment
