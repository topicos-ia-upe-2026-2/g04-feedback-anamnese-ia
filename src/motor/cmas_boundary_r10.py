"""Keep the scope of coordinated and indirect questions in Portuguese."""

import re

from motor.segments import unquoted_text
from motor.turn_type import TOPIC_SHIFT, normalize_text, segment_question_shape

REQUEST_PREAMBLE = re.compile(
    r'^(?:e\s+)?(?:d(?:[oa]s?|est[ea]s?|ess[ea]s?|aquel[ea]s?)|sobre|'
    r'quanto a[os]?|em relação a[os]?|a respeito d[oa]s?|já que|visto que|uma vez que|'
    r'como você (?:disse|falou|mencionou|comentou|contou))\s+[^?.!;,]+,\s*',
)
INDIRECT_REQUEST = re.compile(
    r'^(?:(?:e|agora|então)[,\s]+)?(?:por favor[,\s]+)?(?:me\s+)?'
    r'(?P<verb>diz|lembra|aponta|indica)\s+(?=(?:se|quando|onde|como|qual|quais|'
    r'quanto|quanta|quantos|quantas|por que|de que|em que|o que|quem)\b)',
)
COORDINATOR = re.compile(r'^e\s+')
ADMINISTRATIVE_TOPIC = re.compile(
    r'\b(?:cadastro|recepção|recepcionista|senha|assinatura|carteirinha|convênio|'
    r'agendamento|agendar|recibo|segunda via|formulário|estacionamento)\b',
)
CLINICAL_OPENING = re.compile(
    r'\b(?:dor(?:es)?|doer|doeu|dói|doendo|inch\w+|enjoos?|vomit\w*|diarreia|intestino)\b',
)


def visible(text):
    return normalize_text(unquoted_text(text))


def standard_request(wording):
    request = INDIRECT_REQUEST.match(wording)
    if request is None:
        return wording
    verb = 'mostre' if request['verb'] in ('aponta', 'indica') else 'diga'
    return f'{verb} {wording[request.end():]}'


def wording_for_type(text, *, colloquial=True):
    """Present equivalent known request forms only to the type classifier."""
    wording = visible(text)
    preamble = REQUEST_PREAMBLE.match(wording)
    request = wording[preamble.end():] if preamble else wording
    standard = standard_request(request) if colloquial else request
    if segment_question_shape(standard) and (preamble or standard != wording):
        return standard
    return text


def student_type(classifier, text, speaker, history, *, colloquial):
    return classifier(wording_for_type(text, colloquial=colloquial), speaker, history)


def coordinated_questions(left, right):
    return (left.endswith('?') and right.endswith('?') and COORDINATOR.match(right)
            and not any(TOPIC_SHIFT.search(part) or ADMINISTRATIVE_TOPIC.search(part) for part in (left, right)))


def student_boundaries(text, limits):
    result = []
    for start, end in limits:
        if result and '\n' not in text[result[-1][1]:start]:
            left = visible(text[slice(*result[-1])])
            right = visible(text[start:end])
            if (coordinated_questions(left, right)
                    or (REQUEST_PREAMBLE.fullmatch(left) and segment_question_shape(standard_request(right)))):
                result[-1] = (result[-1][0], end)
                continue
        result.append((start, end))
    return result


def type_history(history):
    return [dict(item, text=wording_for_type(item['text'])) if item['speaker'] == 'student' else item
            for item in history]


def recover_opening_report(segments):
    if len(segments) != 1 or segments[0]['motivos'] != ['baixa_confianca_tipo']:
        return segments
    wording = visible(segments[0]['text'])
    if '?' not in wording and CLINICAL_OPENING.search(wording) and not ADMINISTRATIVE_TOPIC.search(wording):
        return [dict(segments[0], tipo='relato_espontaneo', status_tipo='ok', motivos=[])]
    return segments
