"""Deterministic boundaries for classifying acts inside reviewed Portuguese turns."""
import re
import unicodedata

QUOTE_ENDS = {'"': '"', "'": "'", '“': '”', '‘': '’', '«': '»'}
ABBREVIATIONS = {
    'ap', 'aprox', 'av', 'dr', 'dra', 'etc', 'ex', 'obs', 'pág', 'prof', 'profa', 'sr', 'sra', 'srta',
}
PUNCTUATION = re.compile(r'[.!?;]+|\n')
BEFORE_PERIOD = re.compile(r'([^\W\d_]+)$')
REQUEST_START = (
    r'(?:(?:me\s+)?(?:conte|conta|diga|diz|fale|fala|descreva|descreve)\b|'
    r'(?:posso|pode|poderia|você\s+(?:pode|poderia|consegue|tem|teve|usa|usou|sente|sentiu|notou|percebeu|fuma))'
    r'\b[^.!?;\n]*\?)'
)
QUESTION_START = r'(?:quando|onde|como|quanto|qual|quais|por\s+que|o\s+que)\b[^.!?;\n]*\?'
TRANSITION = re.compile(
    r',\s*(?=(?:(?:e|mas)\s+)?' + REQUEST_START + r'|(?:e|mas)\s+' + QUESTION_START + ')'
    r'|\s+(?=(?:e|mas)\s+' + REQUEST_START + ')',
    re.IGNORECASE,
)


def scan_quotes(text):
    visible = list(text)
    sentence_ends = set()
    closing = None
    for index, char in enumerate(text):
        apostrophe = (char in ("'", '’') and 0 < index < len(text) - 1
                      and text[index - 1].isalnum() and text[index + 1].isalnum())
        if closing is not None:
            visible[index] = ' '
            if char == closing and not apostrophe:
                after = text[index + 1:]
                if text[index - 1] in '.!?' and after[:1].isspace() and after.lstrip()[:1].isupper():
                    sentence_ends.add(index + 1)
                closing = None
        elif char in QUOTE_ENDS and not apostrophe:
            closing = QUOTE_ENDS[char]
            visible[index] = ' '
    return ''.join(visible), sentence_ends


def unquoted_text(text):
    """Mask quotations without shifting character offsets or exposing quoted question marks."""
    return scan_quotes(text)[0]


def protected_period(text, index):
    if index and index + 1 < len(text) and text[index - 1].isdigit() and text[index + 1].isdigit():
        return True
    match = BEFORE_PERIOD.search(text, max(0, index - 12), index)
    if match is None:
        return False
    word = match.group(1)
    if word.casefold() == 'p' and text[index + 1:].lstrip().casefold().startswith('ex.'):
        return True
    return word.casefold() in ABBREVIATIONS or len(word) == 1 and word.isascii() and word.isupper()


def split_segments(text):
    """Return the nonempty act fragments as half-open offsets in the original text."""
    if unicodedata.is_normalized('NFC', text):
        return segment_boundaries(text)
    # NFC can combine differently encoded accents in abbreviations and request cues.
    # Retain the end of each original character cluster so evidence still slices the source.
    clusters = [0, *(i for i, char in enumerate(text) if i and not unicodedata.category(char).startswith('M')),
                len(text)]
    normalized, offsets = [], [0]
    for start, end in zip(clusters, clusters[1:]):
        chunk = unicodedata.normalize('NFC', text[start:end])
        normalized.append(chunk)
        offsets.extend(min(start + step, end) for step in range(1, len(chunk)))
        offsets.append(end)
    return [(offsets[start], offsets[end]) for start, end in segment_boundaries(''.join(normalized))
            if offsets[start] < offsets[end]]


def segment_boundaries(text):
    visible, cuts = scan_quotes(text)
    cuts.add(len(text))
    for mark in PUNCTUATION.finditer(visible):
        token = mark.group()
        if token == '.' and protected_period(visible, mark.start()):
            continue
        if len(token) > 1 and not token.strip('.'):
            continue
        cuts.add(mark.end())
    cuts.update(match.end() for match in TRANSITION.finditer(visible))

    fragments = []
    start = 0
    for end in sorted(cuts):
        part = text[start:end]
        if part.strip():
            fragments.append((start + len(part) - len(part.lstrip()), start + len(part.rstrip())))
        start = end
    return fragments


def summarize_segment_types(labels):
    """Keep a primary type for callers that consume one label per turn."""
    first = None
    for label in labels:
        if label == 'pergunta':
            return label
        if first is None:
            first = label
    return first
