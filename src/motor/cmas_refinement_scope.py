"""Apply explicit wording corrections only inside a single, determinate inquiry scope."""

import re

from motor.cmas_concept_grounding import normalized_words, visible_words
from motor.cmas_refinement_attributes import PRESENCE, refine_explicit_attribute
from motor.cmas_refinement_grounding import AREAS, ground_explicit_name

ASIDE = re.compile(r'\b(?:após|enquanto|antes (?:da|do|de|que)|depois (?:da|do|de|que)|porque|já que|pois)\b')
DATE_REQUEST = re.compile(r'\b(?:quando|em qu(?:e|al) (?:dia|data|mês|ano|horário)|que horas?)\b')
BODY_PLACE = re.compile(r'^(?:em )?qu(?:e|al) lugar d[eo] (?:corpo|braço|rosto|peito|ombro|perna|mão|pé)\b')
SITE = r'(?:' + '|'.join(AREAS.values()) + r')'
COORDINATED_SITES = re.compile(r'\b' + SITE + r'\s+(?:e|ou)\s+(?:n[oa]s?\s+)?' + SITE + r'\b')


def scoped_refinement(text, acts):
    if not acts or any(not act['value'] for act in acts):
        return acts
    wording = visible_words(text)
    if (wording != normalized_words(text) or ASIDE.search(wording) or BODY_PLACE.match(wording)
            or COORDINATED_SITES.search(wording)):
        return acts
    named = ground_explicit_name(text, acts)
    if PRESENCE.match(wording) and DATE_REQUEST.search(wording):
        return named
    return refine_explicit_attribute(text, named)
