"""Preserve grammatical preambles and recognize requests to identify a symptom."""

import re

from motor.segments import unquoted_text
from motor.turn_type import segment_question_shape

CONDITIONAL_PREAMBLE = re.compile(r'^(?:e )?(?:se|caso|desde que|contanto que)\b[^?.!;]+,$')
IDENTIFICATION_REQUEST = re.compile(
    r'^(?:por favor[, ]+)?(?:me )?(?:aponte|indique) (?:exatamente )?'
    r'(?:onde|qual|quais|em que|de que|em qual|em quais)\b',
)


def visible(text):
    return ' '.join(unquoted_text(text).casefold().split())


def student_boundaries(text, spans):
    result = []
    for start, end in spans:
        if (result and CONDITIONAL_PREAMBLE.fullmatch(visible(text[slice(*result[-1])]))
                and segment_question_shape(visible(text[start:end]))):
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result


def student_type(classifier, text, speaker, history):
    if speaker == 'student' and IDENTIFICATION_REQUEST.match(visible(text)):
        return 'pergunta'
    return classifier(text, speaker, history)


def patient_question_history(history):
    return [
        dict(row, text=re.sub(r'\b(?:aponte|indique)\b', 'Mostre', row['text'], count=1, flags=re.IGNORECASE))
        if row['speaker'] == 'student' and IDENTIFICATION_REQUEST.match(visible(row['text'])) else row
        for row in history
    ]
