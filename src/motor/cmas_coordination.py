"""Associate explicit independent inquiries inside one clinical speech segment."""

import re
import unicodedata

from motor.model import ModelOutputError, validate_acts
from motor.segments import unquoted_text

CUES = {
    'since when check': r'desde quando|desde que (?:dia|mês|época|ano)',
    'when check': r'a que horas?|em que (?:momento|horário)',
    'duration check': r'(?:por )?quanto tempo(?!\s+(?:depois|antes|faz)\b)',
    'frequency check': r'com que frequência|quantas vezes|em quantos dias|em quantas noites',
    'location check': r'em qu(?:e|ais) (?:pontos?|partes?) d[oa] (?:corpo|braço|perna|rosto|cabeça|mão|pé)',
}
CUE = re.compile(r'\b(?:' + '|'.join('(?:' + pattern + ')' for pattern in CUES.values()) + r')\b', re.IGNORECASE)
CONNECTOR = re.compile(r'\s*,?\s+e\s+(?=(?:(?:me\s+)?(?:diga|conte)\s+)?' + CUE.pattern + ')', re.IGNORECASE)
UNSAFE_SCOPE = re.compile(
    r'\b(?:ou|nem|exceto|enquanto|caso|depois que|antes que)\b|'
    r'(?<!desde )\bquando\b|^\s*se\b|\bse\s+(?:voltar|continuar|tiver|tomar|começar|piorar)\b',
    re.IGNORECASE,
)


def inquiry_parts(text):
    if unquoted_text(text) != text or UNSAFE_SCOPE.search(text):
        return None
    joins = list(CONNECTOR.finditer(text))
    if len(joins) != 1:
        return None
    join = joins[0]
    clauses = (text[:join.start()], text[join.end():])
    result = []
    for clause in clauses:
        hits = list(CUE.finditer(clause))
        cleaned = clause.strip(' ,;?.!')
        if len(hits) != 1 or len(cleaned.split()) < 4 or re.search(r'[?.!;]', cleaned):
            return None
        cue = hits[0].group()
        label = next(key for key, pattern in CUES.items() if re.fullmatch(pattern, cue, re.IGNORECASE))
        result.append((cleaned + '?', label))
    return result


def extract_coordinated(extractor, text, history, *, aliases=None):
    """Use two extractions only if their returned attributes agree with the explicit requests."""
    parts = inquiry_parts(text)
    if parts is None:
        return extractor(text, history)

    def attempt(clause, context, attribute):
        try:
            acts = validate_acts(extractor(clause, context))
        except (ModelOutputError, RuntimeError, TimeoutError):
            return None
        if len(acts) != 1 or not acts[0]['value'] or set(acts[0]['attributes']) != {attribute}:
            return None
        return acts[0]

    (left, first_attribute), (right, second_attribute) = parts
    first = attempt(left, history, first_attribute)
    second = attempt(right, [*history[-1:], {'speaker': 'student', 'text': left}], second_attribute)
    if first is None or second is None:
        return extractor(text, history)

    pairs = {}
    aliases = aliases or {}
    for act in (first, second):
        attribute = act['attributes'][0]
        slot = act['slot']
        value = ' '.join(unicodedata.normalize('NFC', act['value']).casefold().split())
        key = slot, aliases.get((slot, value), value)
        if key not in pairs:
            pairs[key] = dict(act, attributes=[])
        if attribute not in pairs[key]['attributes']:
            pairs[key]['attributes'].append(attribute)
    return list(pairs.values())
