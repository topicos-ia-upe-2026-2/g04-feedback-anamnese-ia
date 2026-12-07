"""Compose a localized clinical concept only from an explicit phrase in the question."""

import re

from motor.cmas_concept_grounding import normalized_words, question_scope, visible_words

SITES = {
    'abdomen': r'abd[oô]men?|barriga',
    'ankle': r'tornozelos?',
    'arm': r'braços?',
    'back': r'costas',
    'calf': r'panturrilhas?',
    'chest': r'peito|tórax',
    'ear': r'ouvidos?|orelhas?',
    'elbow': r'cotovelos?',
    'eyelid': r'pálpebras?',
    'finger': r'(?:juntas dos )?dedos?(?!\s+d[oe]s?\s+p[ée]s?)',
    'foot': r'pés?',
    'forearm': r'antebraços?',
    'hand': r'mãos?',
    'heel': r'calcanhar(?:es)?',
    'hip': r'quadris?|quadril',
    'knee': r'joelhos?',
    'leg': r'pernas?',
    'lower back': r'lombar',
    'neck': r'pescoço',
    'shoulder': r'ombros?',
    'throat': r'garganta',
    'toe': r'dedos? d[oe]s? pés?',
    'tongue': r'língua',
    'wrist': r'punhos?|pulsos?',
}
SYMPTOMS = {
    'burning': (r'queimação|ardência', ('burning sensation', 'burning', 'stinging')),
    'numbness': (r'dormência', ('numbness',)),
    'pain': (r'dor(?:es)?|fisgadas?|doeu|doer|dói', ('pain', 'ache', 'discomfort')),
    'stiffness': (r'rigidez', ('stiffness',)),
    'swelling': (r'inchaço', ('swelling',)),
    'tightness': (r'aperto', ('tightness', 'discomfort', 'pressure')),
    'tingling': (r'formigamentos?|formigou|formigam', ('tingling', 'pins and needles')),
    'tremor': (r'tremor(?:es)?', ('tremor', 'shaking')),
    'weakness': (r'fraqueza', ('weakness',)),
}
TEST_NAMES = {
    'x-ray': r'raio[ -]?x|radiografia',
    'ultrasound': r'ultrassom|ultrassonografia',
}


def dictionary_pattern(terms, prefix='v'):
    return '|'.join(f'(?P<{prefix}{i}>{pattern})' for i, pattern in enumerate(terms))


AREA = dictionary_pattern(SITES.values(), 'a')
SYMPTOM = dictionary_pattern(pattern for pattern, _ in SYMPTOMS.values())
AREA_GROUPS = tuple(SITES)
SYMPTOM_GROUPS = tuple(SYMPTOMS)
SYMPTOM_MENTION = re.compile(r'(?<!\w)(?:' + '|'.join(pattern for pattern, _ in SYMPTOMS.values()) + r')(?!\w)')
TESTS = re.compile(r'(?<!\w)(?:' + dictionary_pattern(TEST_NAMES.values()) + r')(?!\w)')
POSTPOSED = re.compile(r'(?<!\w)(?:' + SYMPTOM + r')\s+(?:n[oa]s?|d[oa]s?|em)\s+(?:' + AREA + r')(?!\w)')
PREPOSED = re.compile(r'^(?:em )?qu(?:e|al) (?:ponto|parte|região) d[oa]s? (?:' + AREA + r')'
                      r' (?:você )?(?:sente|sentiu|nota|notou|fica|ficou|aparece|apareceu) (?:[ao] )?(?:'
                      + SYMPTOM + r')(?!\w)')
FORBIDDEN = re.compile(r'\b(?:ou|enquanto|após|quando|depois|antes|se|já que|pois|porque)\b')
NEXT_SITE = re.compile(r'\s*,?\s+(?:e|ou)\s+(?:(?:n[oa]s?|d[oa]s?|em)\s+)?(?:' + AREA + r')(?!\w)')


def localized_name(question, original):
    if len(SYMPTOM_MENTION.findall(question)) != 1:
        return None
    match = POSTPOSED.search(question) or PREPOSED.match(question)
    if not match or NEXT_SITE.search(question, match.end()):
        return None
    if FORBIDDEN.search(re.sub(r'^desde quando\b', '', question[:match.start()])):
        return None
    site = next(value for i, value in enumerate(AREA_GROUPS) if match[f'a{i}'] is not None)
    if site == 'back' and original.startswith(('low back ', 'lower back ', 'upper back ')):
        return None
    symptom = next(value for i, value in enumerate(SYMPTOM_GROUPS) if match[f'v{i}'] is not None)
    compatible_values = SYMPTOMS[symptom][1]
    if not original or any(original == value or original.endswith(' ' + value) for value in compatible_values):
        if site == 'abdomen':
            site = 'abdominal'
        return f'{site} {symptom}'
    return None


def compose_explicit_concept(text, acts):
    if len(acts) != 1:
        return acts
    question = visible_words(text)
    if question != normalized_words(text):
        return acts
    question = question_scope(question)
    act, = acts
    current = act['value'].casefold()
    value = None
    if act['slot'] == 'symptom':
        value = localized_name(question, current)
    elif act['slot'] == 'medical test':
        matches = list(TESTS.finditer(question))
        if len(matches) == 1 and not FORBIDDEN.search(question[:matches[0].start()]):
            value = tuple(TEST_NAMES)[int(matches[0].lastgroup[1:])]
            if current and value not in current.split(' / ') and not current.endswith(' ' + value):
                value = None
    return [dict(act, value=value)] if value and value != current else acts
