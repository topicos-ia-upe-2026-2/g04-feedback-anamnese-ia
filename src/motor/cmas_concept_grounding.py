"""Evidence-based concept binding for single symptom inquiries with one attribute."""

import re
import unicodedata
from functools import lru_cache

from motor.segments import split_segments, unquoted_text
from motor.turn_type import TOPIC_SHIFT, segment_question_shape

SYMPTOM_SLOTS = ('symptom', 'symptom (dermatology)')
TARGET_ATTRIBUTES = frozenset({
    'when check', 'since when check', 'duration check', 'frequency check', 'location check',
})
GENERIC_VALUES = frozenset({'', 'pain', 'symptom', 'symptoms', 'problem', 'discomfort', 'complaint'})
ATTRIBUTE_CUE = re.compile(
    r'\b(?:quanto tempo|em que (?:ponto|parte|momento|horário)|em qual parte|quanto dura|'
    r'onde|desde quando|com que frequência|quantas vezes|em quantos dias)\b',
)
LEADING_CONDITION = re.compile(r'^(?:quando|enquanto|se|depois que|antes que)\b[^,]+,\s*')
TRAILING_CONDITION = re.compile(r'\s+(?:quando|enquanto|se|depois que|antes que|durante)\b')
TOPIC = re.compile(
    r'^(?:certo[, ]+|agora[, ]+)?(?:voltando [àa]|sobre\b|'
    r'(?:quero|queria|vamos) (?:voltar|começar)\b|'
    r'(?:estou|estamos) falando\b|(?:vou anotar|anotei|já registrei)\b)',
)
REFERENCE = re.compile(
    r'\b(?:isso|aquilo|ess[ea] (?:dor|episódio|sensação|crise|aperto|incômodo)|'
    r'ess[ea]s? (?:travadas|crises|episódios)|(?:a|o) (?:aperto|apito)|dor ali)\b'
    r'|\b(?:ele|ela) (?:se |vem |já )?(?:apareceu|aparece|durou|dura|estendeu|'
    r'levou|começou|fica|sai|aconteceu|acontece)\b',
)
ELLIPSIS = re.compile(
    r'(?:e )?(?:(?:me )?(?:diga|conte|diz|fala) )?'
    r'(?:(?:até aliviar, |em cada episódio, |de quando começa até parar, )?'
    r'(?:quanto tempo|(?:levou|leva|dá) quanto tempo|por quanto tempo|faz quanto tempo|'
    r'desde quando|com que frequência|quantas vezes|quando|em que momento|em que horário|onde|em que lugar)'
    r'(?: (?:isso|ele|ela|você|aconteceu|acontece|apareceu|aparece|durou|dura|começou|'
    r'sente|sentiu|foi|é|se repete|vem acontecendo|tem acontecido|tem sentido|'
    r'levou para passar|pra passar|para passar|levou pra passar))*'
    r'|(?:é|fica) (?:mais )?(?:em qual mão|em que lado|de um lado só ou dos dois|'
    r'para o meio ou para um lado))[?.!]?',
)
SHORT_ANSWER = re.compile(
    r'^(?:sim|não|bem|lá|perto|do lado|no (?:fim|meio|começo)|essa semana|'
    r'antes|depois|logo|só|uns|umas|cerca|acho que|faz|desde|quase|mais ou menos|\d)\b',
)
CHIEF_COMPLAINT = re.compile(r'^(?:eu )?(?:vim (?:porque|por causa)|o que me trouxe|queria falar)\b')
ACKNOWLEDGMENT = re.compile(
    r'^(?:oi|olá|bom dia|boa tarde|boa noite|sim|não|pode|entendi|está bem|tá certo|tudo bem|certo)[.! ]*$',
)


def normalized_words(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def visible_words(text):
    return normalized_words(unquoted_text(text))


@lru_cache(maxsize=512)
def word_pattern(term):
    return re.compile(r'(?<!\w)' + re.escape(term) + r'(?!\w)')


def mentioned_values(text, vocabulary):
    matches = [(match.start(), match.end(), label)
               for term, label in vocabulary for match in word_pattern(term).finditer(text)]
    # A nested match for "dor" cannot compete with "dor no pulso".
    return {label for start, end, label in matches if not any(
        left <= start and end <= right and (left < start or end < right) for left, right, _ in matches
    )}


def question_scope(text):
    first = LEADING_CONDITION.match(text)
    if first and ATTRIBUTE_CUE.search(text, first.end()):
        text = text[first.end():]
    for switch in TRAILING_CONDITION.finditer(text):
        prefix = text[:switch.start()]
        if ATTRIBUTE_CUE.search(prefix) and not prefix.endswith('desde'):
            return prefix
    return text


def history_values(history, vocabulary, *, replacing_specific):
    if not history:
        return set()
    newer = visible_words(history[-1]['text'])
    current = mentioned_values(newer, vocabulary)
    if current:
        prior = (mentioned_values(visible_words(history[-2]['text']), vocabulary)
                 if len(history) >= 2 and history[-1]['speaker'] == 'patient' else set())
        if (replacing_specific and history[-1]['speaker'] == 'patient' and not current & prior
                and len(split_segments(history[-1]['text'])) > 1):
            return set()
        return current | prior
    if (len(history) >= 2 and history[-1]['speaker'] == 'patient' and history[-2]['speaker'] in ('student', 'doctor')
            and len(newer.split()) <= 12 and SHORT_ANSWER.match(newer) and not re.search(r'\b(?:e|também)\b', newer)):
        return mentioned_values(visible_words(history[-2]['text']), vocabulary)
    return set()


def ground_single_attribute(text, history, acts, terminology, *, same_turn=None):
    if not acts or len(acts) != 1:
        return acts
    act = acts[0]
    slot, attrs = act['slot'], act['attributes']
    if slot not in SYMPTOM_SLOTS or len(attrs) != 1 or attrs[0] not in TARGET_ATTRIBUTES:
        return acts

    vocabulary = [(term, label) for (category, term), label in terminology.items() if category in SYMPTOM_SLOTS]
    visible = visible_words(text)
    if visible != normalized_words(text):
        return acts
    question = question_scope(visible)
    options = mentioned_values(question, vocabulary)
    if len(options) > 1:
        return acts
    explicit = options - GENERIC_VALUES
    if question != visible and not explicit:
        return acts

    if not explicit and (REFERENCE.search(question) or ELLIPSIS.fullmatch(question)):
        prior = visible_words(same_turn or '')
        anchored = mentioned_values(prior, vocabulary) if TOPIC.match(prior) or '?' in prior else set()
        if not anchored:
            anchored = history_values(history[-2:], vocabulary,
                                      replacing_specific=act['value'].casefold() not in GENERIC_VALUES)
        if options == {'pain'}:
            anchored = {value for value in anchored if value.endswith(' pain')}
        options = anchored - GENERIC_VALUES

    if len(options) != 1:
        return acts
    (label,) = options
    if label in GENERIC_VALUES or label not in {name for (category, _), name in terminology.items() if category == slot}:
        return acts
    return [dict(act, value=label)]


def spontaneous_report(text, history, original, terminology):
    wording = visible_words(text)
    if original == 'pergunta' or '?' in wording or ACKNOWLEDGMENT.fullmatch(wording):
        return False
    vocabulary = [(term, label) for (_, term), label in terminology.items()]
    if not mentioned_values(wording, vocabulary):
        return False
    if TOPIC_SHIFT.search(wording):
        return True
    student = next((turn for turn in reversed(history) if turn['speaker'] == 'student'), None)
    if student is not None and segment_question_shape(visible_words(student['text'])):
        return False
    return bool(CHIEF_COMPLAINT.match(wording) or (original in (None, 'resposta') and len(wording.split()) >= 5))
