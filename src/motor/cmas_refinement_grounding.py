"""Ground a single extracted act in explicit wording using compositional names."""

import re

from motor.cmas_concept_composition import SITES, compose_explicit_concept
from motor.cmas_concept_grounding import normalized_words, question_scope, visible_words
from motor.cmas_refinement_attributes import (
    DURATION,
    FACILITY,
    FREQUENCY,
    SINCE,
    VALUE,
    WHEN,
)

RESTRICTED = re.compile(r'\b(?:ou|enquanto|depois que|antes que|porque|já que|pois|caso)\b')
MULTIPLE = re.compile(r'\b(?:e|ou|além d[aeo]s?)\s+(?:(?:[ao]s?|ter|teve|tem|sentir|sentiu)\s+)?'
                      r'(?:dor|inchaço|rigidez|tosse|chiado|coceira|formigamento|diarreia|dormência|cansaço)\b')
DIRECT_OTHER = re.compile(r'\b(?:e|ou)\s+(?:qual|quanto|quantas|onde|em que|desde quando)\b')
JOINT = re.compile(r'\s*,?\s+e\s+(?=(?:em que|em qual|qual|quanto|quantas|onde|desde|por quanto|como)\b)')
CUE_LABELS = ((WHEN, 'when check'), (SINCE, 'since when check'), (DURATION, 'duration check'),
              (FREQUENCY, 'frequency check'), (FACILITY, 'where check'), (VALUE, 'value check'))

# These are input recognizers. They never change the CMAS evaluation equivalence table.
SOURCE_LABELS = (
    ('symptom', 'hemoptysis', r'\bsangue\b[^?.;,]{0,30}\b(?:catarro|escarro)\b'),
    ('symptom', 'hematuria', r'\bsangue\b[^?.;,]{0,26}\b(?:urina|xixi)\b'),
    ('symptom', 'diarrhea', r'\bdiarreia\b'),
    ('symptom', 'wheezing', r'\b(?:com chiado|chiado no peito|chiado ao respirar)\b(?!\s+no ouvido)'),
    ('symptom', 'fatigue', r'\b(?:cansaço|fadiga|sem energia)\b'),
    ('symptom', 'light sensitivity', r'\b(?:incômodo com a claridade|sensibilidade à luz)\b'),
    ('medical test', 'temperature measurement', r'\b(?:mediu|medir|medição da) a?\s*temperatura\b'),
    ('medical test', 'polysomnography', r'\bpolissonografia\b'),
    ('medical test', 'hemoglobin a1c test', r'\bhemoglobina glicada\b'),
    ('medical test', 'spirometry', r'\bespirometria\b'),
    ('medical test', 'hysteroscopy', r'\bhisteroscopia\b'),
    ('medication', 'salbutamol', r'\bsalbutamol\b'),
    ('medication', 'prednisolone', r'\bprednisolona\b'),
    ('medication', 'levothyroxine', r'\blevotiroxina\b'),
    ('medication', 'metformin', r'\bmetformina\b'),
    ('medication', 'cholestyramine', r'\bcolestiramina\b'),
    ('habit', 'soft drink consumption', r'\b(?:bebe|beber|toma|tomar|consome|consumir) refrigerante\b'),
)
LABELS = tuple((slot, name, re.compile(pattern)) for slot, name, pattern in SOURCE_LABELS)
AREAS = dict(SITES, lip=r'lábios?', chin=r'queixo', thumb=r'polegar(?:es)?', scalp=r'couro cabeludo',
             jaw=r'mandíbula|maxilar', cheek=r'bochechas?', sole=r'plantas? dos? pés?')
AMENDED_LOCATIVE = re.compile(r'^(?:e )?onde(?: exatamente)? n[oa]s? (.+)')
PREPARED_LOCATIVE = re.compile(r'\b(?:com )?[ao] (.+?) (formigando|inchado|inchada|dormente|travando|tremendo)\b')
NOUN_LOCATIVE = re.compile(r'\b(queimação|dormência|inchaço|formigamento|rigidez|dor|tremor) '
                           r'(?:n[oa]s?|d[oa]s?|debaixo d[oa]) (.+)')
NAMES = {'formigando': 'tingling', 'inchado': 'swelling', 'inchada': 'swelling', 'dormente': 'numbness',
         'travando': 'locking', 'tremendo': 'tremor', 'queimação': 'burning', 'dormência': 'numbness',
         'inchaço': 'swelling', 'formigamento': 'tingling', 'rigidez': 'stiffness', 'dor': 'pain', 'tremor': 'tremor'}
IMAGING = {'abdome': 'abdominal', 'abdômen': 'abdominal', 'rins': 'renal', 'tireoide': 'thyroid',
           'quadril': 'hip', 'pelve': 'pelvic'}


def area_at(text):
    sites = {area for area, pattern in AREAS.items() if re.match(r'(?:' + pattern + r')(?!\w)', text)}
    return next(iter(sites)) if len(sites) == 1 else None


def localized(text, original):
    post = NOUN_LOCATIVE.search(text)
    if post:
        word, area = post.groups()
        site = area_at(area)
    else:
        pre = PREPARED_LOCATIVE.search(text)
        if pre:
            area, word = pre.groups()
            site = area_at(area)
        else:
            where = AMENDED_LOCATIVE.match(text)
            if not where:
                return None
            site = area_at(where[1])
            cues = [source for source in NAMES if re.search(r'\b' + source + r'\b', where[1])]
            if len(cues) != 1:
                return None
            word, = cues
    name = NAMES[word]
    related = (not original or original == name or original.endswith(' ' + name)
               or name == 'burning' and original == 'burning sensation')
    if site and related and (site != 'back' or not original.startswith(('upper back ', 'lower back ', 'low back '))):
        return f'{"abdominal" if site == "abdomen" else site} {name}'
    return None


def ground_two_explicit_names(text, acts):
    wording = visible_words(text)
    if wording != normalized_words(text) or RESTRICTED.search(wording):
        return acts
    parts = JOINT.split(wording.rstrip('?!.'))
    if len(parts) != 2 or any(re.search(r'[?;]', part) for part in parts):
        return acts
    clauses = {label: part for part in parts for cue, label in CUE_LABELS if cue.match(part)}
    if len(clauses) != 2 or {tuple(act['attributes']) for act in acts} != {(label,) for label in clauses}:
        return acts
    return [ground_explicit_name(clauses[act['attributes'][0]], [act])[0] for act in acts]


def ground_explicit_name(text, acts):
    if len(acts) == 2:
        return ground_two_explicit_names(text, acts)
    if len(acts) != 1:
        return acts
    act, = acts
    category, value = act['slot'], act['value'].casefold()
    wording = visible_words(text)
    if wording != normalized_words(text) or MULTIPLE.search(wording) or DIRECT_OTHER.search(wording):
        return acts
    wording = question_scope(wording)
    if RESTRICTED.search(wording):
        return acts
    named = {name for slot, name, pattern in LABELS if category == slot and pattern.search(wording)}
    if len(named) > 1:
        return acts
    if named:
        result, = named
        if result == 'fatigue' and 'fatigue' not in value and value != 'tiredness':
            return acts
    elif category == 'symptom':
        result = localized(wording, value)
        if result is None:
            return compose_explicit_concept(text, acts)
    elif category == 'medical test' and (not value or 'ultraso' in value):
        imaging = re.search(r'\bultrassom d[oa]s? (' + '|'.join(IMAGING) + r')\b', wording)
        result = f'{IMAGING[imaging[1]]} ultrasound' if imaging else None
        if result is None and value != 'ultrasound':
            return acts
    elif category == 'travel' and not value and 'destination check' in act['attributes']:
        result = 'travel'
    else:
        return compose_explicit_concept(text, acts)
    return [dict(act, value=result)] if result and result != value else acts
