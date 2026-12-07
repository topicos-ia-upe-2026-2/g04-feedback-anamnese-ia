"""Correct unambiguous attribute cues without reassigning concepts."""

import re

from motor.cmas_concept_grounding import normalized_words, visible_words

DIRECT = r'(?:(?:e|então|certo)[, ]+)?(?:(?:me )?(?:diga|conte|mostre) )?'
WHEN = re.compile(r'^' + DIRECT + r'(?:a que horas?|em que (?:dia|data|horário|momento)|que horas?)\b')
SINCE = re.compile(r'^' + DIRECT + r'desde (?:quando|que (?:dia|mês|época|semana|ano))\b')
DURATION = re.compile(r'^' + DIRECT + r'(?:por quanto tempo|quanto tempo (?:dur(?:a|ou)|lev(?:a|ou)))\b')
FREQUENCY = re.compile(r'^' + DIRECT + r'(?:quantas vezes|com que frequência)\b')
FACILITY = re.compile(r'^' + DIRECT + r'(?:em )?qu(?:e|al) (?:hospital|clínica|unidade|local|lugar|laboratório)\b')
BODY = re.compile(r'^' + DIRECT + r'(?:em )?qu(?:e|al) (?:olho|braço|perna|mão|pé|joelho|lado)\b')
VALUE = re.compile(r'^(?:se [^,;]{3,90}, )?' + DIRECT + r'(?:(?:qual(?: foi)?|que|o) (?:valor|número|índice)|quanto marcou)\b')
COMPOUND = re.compile(r'\b(?:e|ou)\s+(?:(?:me )?(?:diga|conte)\s+)?'
                      r'(?:qu(?:e|al|anto|antas|ando)|(?:desde|em|por) (?:qu\w+|onde)|onde|como)\b|[;?].+\S')
HOW = re.compile(r'^(?:(?:me )?explic(?:a|e) )?como (?:você )?(?:prepar|encaix|aplic|coloc)\w+\b')
PRESENCE = re.compile(r'^(?:você )?(?:chegou a fazer|já fez|fez|realizou)\b')
TEMPORAL = frozenset({'when check', 'since when check', 'duration check', 'frequency check'})
LOCATION = frozenset({'location check', 'where check', 'other check'})


def refine_explicit_attribute(text, acts):
    if len(acts) != 1:
        return acts
    act, = acts
    attributes = set(act['attributes'])
    if not act['value'] or len(attributes) > 1:
        return acts
    question = visible_words(text)
    if question != normalized_words(text) or COMPOUND.search(question):
        return acts
    slot = act['slot']
    attribute = None
    if attributes & TEMPORAL and not attributes - TEMPORAL:
        for pattern, label in ((WHEN, 'when check'), (SINCE, 'since when check'),
                               (DURATION, 'duration check'), (FREQUENCY, 'frequency check')):
            if pattern.match(question):
                attribute = label
                break
    if slot in ('medical test', 'medical history') and not attributes - LOCATION:
        if FACILITY.match(question):
            attribute = 'where check'
        elif BODY.match(question):
            attribute = 'location check'
    if slot == 'medical test' and not attributes - {'other check', 'value check'} and VALUE.match(question):
        attribute = 'value check'
    if slot == 'medical test' and attributes == {'when check'} and PRESENCE.match(question):
        return [dict(act, attributes=[])]
    if slot == 'medication' and HOW.match(question):
        attribute = 'how check'
    return [dict(act, attributes=[attribute])] if attribute and {attribute} != attributes else acts
