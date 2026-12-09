"""Classifica uma anamnese em texto revisado e cruza as perguntas com o roteiro do caso."""
import argparse
import json
import re
import sys
import unicodedata
from collections import deque
from functools import partial
from pathlib import Path

from motor import cmas_boundary_r10
from motor.cmas_administrative_scope import filter_room_organization
from motor.cmas_concept_grounding import ground_single_attribute, spontaneous_report
from motor.cmas_coordination import extract_coordinated
from motor.cmas_refinement_scope import scoped_refinement
from motor.model import (
    ATTRIBUTES,
    SLOTS,
    ModelOutputError,
    get_extractor,
    validate_acts,
)
from motor.segments import split_segments, summarize_segment_types, unquoted_text
from motor.student_request_scope import (
    patient_question_history,
    student_boundaries,
    student_type,
)
from motor.turn_type import SPEAKERS, TURN_TYPES, TurnTypeModel

QUALITY_ERRORS = {'interrompida': 'fala_interrompida', 'inaudivel': 'fala_inaudivel'}
DURATION_CONTEXT = 'mesma_fala_duracao'
GROUNDED_CONTEXT = 'conceito_explicito'
ATTRIBUTE_CONTEXT = 'atributos_explicitos'
PRESENCE_CONTEXT = 'presenca_temporal'
EXPLICIT_DURATION_CONTEXT = 'presenca_temporal_duracao_explicita'
ANCHORED_CONTEXT = 'contexto_ancorado'
COORDINATED_CONTEXT = 'contexto_ancorado_coordenacao'
PRESENCE_CONTEXTS = (PRESENCE_CONTEXT, EXPLICIT_DURATION_CONTEXT)
ATTRIBUTE_CONTEXTS = (ATTRIBUTE_CONTEXT, *PRESENCE_CONTEXTS)
GUIDED_CONTEXTS = (GROUNDED_CONTEXT, *ATTRIBUTE_CONTEXTS)
SAME_TURN_CONTEXTS = ('mesma_fala', 'mesma_fala_v2', DURATION_CONTEXT, *GUIDED_CONTEXTS)
CMAS_CONTEXTS = ('duas_falas', *SAME_TURN_CONTEXTS, 'dois_trechos', ANCHORED_CONTEXT, COORDINATED_CONTEXT)
TEXT_SPEAKERS = {
    'estudante': 'student', 'paciente': 'patient',
    'entrevistador': 'student', 'entrevistadora': 'student', 'entrevistador(a)': 'student',
    'médico': 'student', 'médica': 'student', 'médico(a)': 'student',
    'medico': 'student', 'medica': 'student', 'medico(a)': 'student',
    'falante indefinido': None, 'falante desconhecido': None,
}
LINE_END = re.compile(r'[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]+')


ELLIPTICAL_QUESTION = re.compile(
    r'^(?:e\s+)?(?:por\s+quanto\s+tempo|quanto\s+tempo|faz\s+quanto\s+tempo|'
    r'quando|onde|em\s+qual|piorou|melhorou|voltou|durou)\b'
)
NAMED_REFERENT = re.compile(
    r'\b(?:sobre|retomar|(?:falou|comentou)\s+d[aeo]s?|(?:entender|registrar)\s+[ao]s?|'
    r'voltar\s+[aà]o?)\s+(?!(?:isso|aquilo|tudo)\b)\w'
)


DURATION_QUESTION = re.compile(r'^(?:e\s+)?(?:dura|durou|durava)\s+(?:por\s+)?quanto\s+tempo\b')
NOTE_REFERENT = re.compile(
    r'\banotar\s+(?:a|as|o|os)\s+(?!(?:que|respostas?|perguntas?|dados|informaç(?:ão|ões))\b)[^\W\d_]'
)


ELLIPTICAL_DURATION = re.compile(
    r'^(?:e\s+)?(?:quanto\s+tempo\s+(?:(?:isso|ele|ela)\s+)?(?P<end>durou|dura|durava)'
    r'|(?P<start>durou|dura|durava)\s+(?:por\s+)?quanto\s+tempo)\s*\?$'
)
DURATION_REFERENT = re.compile(
    r'^(?:(?:vou|quero|queria)\s+)?(?:anotar|registrar|retomar)\s+(?:a|as|o|os)\s+([^.!?;]+)[.!]?$'
)
DURATION_TOPIC = re.compile(r'^sobre\s+(?:a|as|o|os)\s+([^.!?;]+)[.!]?$')
DURATION_ALIASES = Path(__file__).resolve().parents[1] / 'configs/cmas_equivalencias_v3.json'


GROUNDED_ALIASES = DURATION_ALIASES.with_name('cmas_equivalencias_v4.json')
LOCATION_FOLLOWUP = re.compile(
    r'^(?:(?:conte|diga)\s+)?onde\s+mais\s+(?:apareceu|ocorreu|você\s+sentiu)\s+(?:a|as|o|os)\s+(.+?)[.!?]?$'
)
EYEDROP_USE = re.compile(r'^(?:você\s+)?(?:usa|está usando)\s+(?:algum\s+)?colírio\?$')
SOAP_USE = re.compile(r'^(?:você\s+)?(?:tem usado|está usando|usou)\s+(?:algum\s+|um\s+)?sabonete novo\?$')


COMPOUND_ATTRIBUTE_REQUEST = re.compile(
    r'\b(?:e|ou)\s+(?:desde quando|quando|onde|quanto|como|por que|qual|descreva|diga|conte)\b'
)
ELAPSED_SYMPTOM_TIME = re.compile(
    r'^(?:e\s+)?(?:faz|há)\s+quanto\s+tempo\s+(?:que\s+)?(?:(?:isso|ele|ela)\s+)?'
    r'(?:acontece|vem\s+acontecendo|se\s+repete)\s*\?$'
)
SYMPTOM_PROGRESSION = re.compile(
    r'^(?:e\s+)?(?:piorou|melhorou|mudou)\s+desde\s+'
    r'(?:o\s+(?:primeiro dia|começo|início)|que\s+começou|ontem)\s*\?$'
)
SYMPTOM_IMPACT = re.compile(
    r'^(?:(?:o|a|os|as)\s+)?(.+?)\s+(?:atrapalha|prejudica)\s+'
    r'(?:(?:o|a|as|os|seu|sua|suas)\s+)?(?:trabalho|sono|rotina|atividades?)\s*\?$'
)
SYMPTOM_DESCRIPTION = re.compile(r'^(?:me\s+)?descreva\s+(?:o|a|os|as)\s+([^.?!]+)[.?!]?$')
DESCRIPTION_CONTEXT = re.compile(r'\s+(?:quando|ao|durante)\s+')


BARE_TEMPORAL_SWELLING = re.compile(
    r'^(?:e\s+)?(?:(?:o|a|os|as|seu|sua|seus|suas)\s+(?!(?:que|quê)\b)[^\W\d_]+\s+)?'
    r'(?:fica|ficou|ficam|ficaram|está|estão|estava|estavam)\s+inchad[oa]s?\s+depois\s*\?$'
)


def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def parse_text_dialogue(source, dialogue_id):
    """Convert marked text to turns with half-open offsets into the unmodified input."""
    turns = []
    offset = 0
    for number, raw_line in enumerate(source.splitlines(keepends=True), 1):
        line = LINE_END.sub('', raw_line)
        bom = int(number == 1 and line.startswith('\ufeff'))
        line = line[bom:]
        if line.strip():
            label, colon, content = line.partition(':')
            role = normalize_text(label).casefold()
            if line[0].isspace() and turns:
                turn = turns[-1]
                turn['origem']['fim'] = offset + bom + len(line)
                turn['text'] = source[turn['origem']['inicio']:turn['origem']['fim']]
            elif colon and not line[0].isspace() and role in TEXT_SPEAKERS:
                start = offset + bom + len(label) + 1 + len(content) - len(content.lstrip())
                end = offset + bom + len(line)
                turns.append({'id': str(len(turns) + 1), 'speaker': TEXT_SPEAKERS[role],
                              'text': source[start:end], 'origem': {'inicio': start, 'fim': end}})
            else:
                column = len(line) - len(line.lstrip()) + 1
                raise ValueError(f'Linha {number}, coluna {column}: informe Estudante: ou Paciente: '
                                 'ou indente uma continuação após uma fala.')
        offset += len(raw_line)
    dialogue = {'dialogue_id': dialogue_id, 'turns': turns, 'texto_original': source}
    if not turns:
        raise ValueError('Linha 1, coluna 1: informe pelo menos uma fala com o papel marcado.')
    validate_dialogue(dialogue)
    return dialogue


def quality_issue(turn, text):
    quality = turn.get('qualidade', 'ok')
    if quality != 'ok':
        return QUALITY_ERRORS[quality]
    lowered = unicodedata.normalize('NFC', text).casefold()
    if '[inaudível]' in lowered or '[inaudivel]' in lowered:
        return QUALITY_ERRORS['inaudivel']
    if '[interrompido]' in lowered or '[interrompida]' in lowered:
        return QUALITY_ERRORS['interrompida']
    return None


def validate_dialogue(dialogue):
    if (not isinstance(dialogue, dict) or not isinstance(dialogue.get('dialogue_id'), str)
            or not dialogue['dialogue_id'].strip()):
        raise ValueError('A anamnese precisa de um dialogue_id não vazio')
    turns = dialogue.get('turns')
    if not isinstance(turns, list) or not turns:
        raise ValueError('turns deve conter ao menos uma fala')
    original = dialogue.get('texto_original')
    if 'texto_original' in dialogue and not isinstance(original, str):
        raise ValueError('texto_original deve ser texto')
    previous_end = 0
    ids = set()
    for turn in turns:
        if not isinstance(turn, dict) or not {'id', 'speaker', 'text'} <= turn.keys():
            raise ValueError('Cada fala precisa conter id, speaker e text')
        identifier = turn['id']
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError('Cada fala precisa de um id não vazio')
        if identifier in ids:
            raise ValueError(f'ID de fala repetido: {identifier}')
        if turn['text'] is not None and not isinstance(turn['text'], str):
            raise ValueError(f'A fala {identifier} deve ser texto ou null')
        if turn['speaker'] is not None and not isinstance(turn['speaker'], str):
            raise ValueError(f'O falante da fala {identifier} deve ser texto ou null')
        if turn.get('qualidade', 'ok') not in ('ok', *QUALITY_ERRORS):
            raise ValueError(f'Qualidade inválida na fala {identifier}')
        if 'origem' in turn or original is not None:
            origin = turn.get('origem')
            if not isinstance(origin, dict) or set(origin) != {'inicio', 'fim'}:
                raise ValueError(f'Origem inválida na fala {identifier}')
            start, end = origin['inicio'], origin['fim']
            if (original is None or type(start) is not int or type(end) is not int
                    or not previous_end <= start <= end <= len(original) or original[start:end] != turn['text']):
                raise ValueError(f'Origem incompatível com o texto da fala {identifier}')
            previous_end = end
        ids.add(identifier)


def concept_key(slot, value, aliases):
    normalized = normalize_text(value).casefold() if value is not None else None
    return slot, aliases.get((slot, normalized), normalized)


def rubric_index(roteiro, aliases=None):
    if (not isinstance(roteiro, dict) or not isinstance(roteiro.get('id'), str)
            or not roteiro['id'].strip() or not isinstance(roteiro.get('itens'), list)
            or not roteiro['itens']):
        raise ValueError('O roteiro precisa de id e uma lista não vazia de itens')
    index = {}
    ids = set()
    aliases = aliases or {}
    for item in roteiro['itens']:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id'].strip():
            raise ValueError('Cada item do roteiro precisa de um id não vazio')
        slot, value, attrs = item.get('slot'), item.get('value'), item.get('attributes', [])
        if slot not in SLOTS or (value is not None and not isinstance(value, str)):
            raise ValueError(f'Categoria ou conceito inválido no roteiro: {item["id"]}')
        if not isinstance(attrs, list) or any(attr not in ATTRIBUTES for attr in attrs):
            raise ValueError(f'Atributos inválidos no roteiro: {item["id"]}')
        key = concept_key(slot, value, aliases)
        if item['id'] in ids or key in index:
            raise ValueError(f'Item ou correspondência repetida no roteiro: {item["id"]}')
        index[key] = item
        ids.add(item['id'])
    return index


def classify_turn(turn, history, type_model, extractor, cmas_history=None, cmas_text=None):
    result = {**{key: turn[key] for key in ('id', 'speaker', 'text')}, 'tipo': None,
              'status_tipo': 'inconclusivo', 'status_cmas': 'nao_aplicavel',
              'atos_cmas': None, 'itens_roteiro': [], 'motivos': [], 'encaminhado_cmas': False}
    speaker = turn['speaker']
    text = normalize_text(turn['text'] or '')
    issue = quality_issue(turn, text)
    if issue:
        result['motivos'].append(issue)
    if speaker not in SPEAKERS:
        result['motivos'].append('falante_indefinido')
    if not text:
        result['motivos'].append('fala_vazia')
    if not result['motivos']:
        try:
            kind = type_model(text, speaker, history)
        except (RuntimeError, TimeoutError):
            result['motivos'].append('falha_classificador_tipo')
        else:
            if kind in TURN_TYPES:
                result.update(tipo=kind, status_tipo='ok')
            else:
                result['motivos'].append('baixa_confianca_tipo' if kind is None else 'tipo_invalido')
    if speaker == 'patient' or (result['tipo'] is not None and result['tipo'] != 'pergunta'):
        return result
    result['status_cmas'] = 'inconclusivo'
    if result['tipo'] != 'pergunta':
        return result
    result['encaminhado_cmas'] = True
    try:
        acts = validate_acts(extractor(cmas_text or text, history if cmas_history is None else cmas_history))
    except ModelOutputError as exc:
        result['motivos'].append(exc.code)
    except (RuntimeError, TimeoutError):
        result['motivos'].append('falha_extrator_cmas')
    else:
        result.update(status_cmas='ok', atos_cmas=acts)
    return result


def context_unit(turn):
    text = normalize_text(turn['text'] or '')
    if text and turn['speaker'] in SPEAKERS and not quality_issue(turn, text):
        return {'speaker': turn['speaker'], 'text': text}
    return None


def anchored_history(turn_history, previous):
    return [*turn_history[-1:], previous] if previous is not None else turn_history[-2:]


def evidence_span(turn, start, end):
    span = {'inicio': start, 'fim': end}
    if 'origem' in turn:
        base = turn['origem']['inicio']
        span['origem'] = {'inicio': base + start, 'fim': base + end}
    return span


def has_same_turn_referent(question, previous, context_mode):
    question = normalize_text(question).casefold()
    earlier = previous['text'].casefold()
    if context_mode != 'mesma_fala':
        question = normalize_text(unquoted_text(question))
        earlier = unquoted_text(earlier)
        return bool((ELLIPTICAL_QUESTION.match(question) or DURATION_QUESTION.match(question))
                    and (NAMED_REFERENT.search(earlier) or NOTE_REFERENT.search(earlier)))
    return bool(ELLIPTICAL_QUESTION.match(question) and NAMED_REFERENT.search(earlier))


def explicit_duration_question(question, referent, aliases):
    duration = ELLIPTICAL_DURATION.fullmatch(normalize_text(question).casefold())
    note = DURATION_REFERENT.fullmatch(referent.casefold())
    if duration is None or note is None:
        return None
    name = normalize_text(note[1])
    values = {aliases[slot, name] for slot in ('symptom', 'symptom (dermatology)') if (slot, name) in aliases}
    if len(values) != 1:
        return None
    verb = 'is' if 'dura' in duration.groups() else 'was'
    return f'What {verb} the duration of the {values.pop()}?'


def literal_concepts(text, aliases):
    visible = normalize_text(unquoted_text(text)).casefold()
    return {(slot, canonical) for (slot, form), canonical in aliases.items()
            if re.search(r'(?<!\w)' + re.escape(form) + r'(?!\w)', visible)}


def guided_cmas(extractor, aliases, referent, question, history):
    acts = validate_acts(extractor(question, history))
    if len(acts) > 1:
        return acts
    candidates = literal_concepts(question, aliases)
    if not candidates and referent is not None:
        candidates = literal_concepts(referent, aliases)
    values = {value for _, value in candidates}
    if len(values) != 1 or any(concept_key(act['slot'], act['value'], aliases) in candidates for act in acts):
        return acts
    value = values.pop()
    wording = question.casefold()
    location = LOCATION_FOLLOWUP.fullmatch(wording)
    if location and any(aliases.get((slot, location[1])) == value for slot, _ in candidates):
        retry_question = f'Where else did you have {value}?'
    elif ('medication', 'eye drops') in candidates and EYEDROP_USE.fullmatch(wording):
        retry_question = 'Do you use any medication in the form of eye drops?'
    elif ('exposure', 'soap exposure') in candidates and SOAP_USE.fullmatch(wording):
        retry_question = 'Have you recently used any new soap as a skin exposure?'
    else:
        retry_question = f'{question} [Clinical term: {value}.]'

    try:
        retry = validate_acts(extractor(retry_question, history))
    except (ModelOutputError, RuntimeError, TimeoutError):
        return acts
    if len(retry) != 1 or concept_key(retry[0]['slot'], retry[0]['value'], aliases) not in candidates:
        return acts
    if acts and set(acts[0]['attributes']) != set(retry[0]['attributes']):
        return acts
    return retry


def explicit_cmas_attribute(question, acts, aliases, *, duration_referent=None):
    if not acts or len(acts) != 1:
        return None
    act = acts[0]
    attributes = act['attributes']
    if act['slot'] not in ('symptom', 'symptom (dermatology)') or not act['value'] or len(attributes) != 1:
        return None
    wording = normalize_text(unquoted_text(question)).casefold()
    if attributes[0] == 'when check' and duration_referent and ELLIPTICAL_DURATION.fullmatch(wording):
        topic = DURATION_TOPIC.fullmatch(normalize_text(duration_referent).casefold())
        if topic and aliases.get((act['slot'], topic[1])) == concept_key(act['slot'], act['value'], aliases)[1]:
            return 'duration check'
    if COMPOUND_ATTRIBUTE_REQUEST.search(wording):
        return None

    if attributes[0] == 'when check':
        if re.match(r'^(?:e\s+)?desde\s+quando\b', wording):
            return 'since when check'
        if ELAPSED_SYMPTOM_TIME.fullmatch(wording):
            return 'duration check'
    if attributes[0] == 'ana factors check':
        if SYMPTOM_PROGRESSION.fullmatch(wording):
            return 'progression check'
        expected = concept_key(act['slot'], act['value'], aliases)[1]
        impact = SYMPTOM_IMPACT.fullmatch(wording)
        if impact and aliases.get((act['slot'], impact[1])) == expected:
            return 'impact check'
        description = SYMPTOM_DESCRIPTION.fullmatch(wording)
        if description:
            subject = DESCRIPTION_CONTEXT.split(description[1], maxsplit=1)[0]
            if aliases.get((act['slot'], subject)) == expected:
                return 'characteristics check'
    return None


def bare_temporal_swelling_presence(question, acts, aliases):
    if not acts or len(acts) != 1:
        return False
    act = acts[0]
    if (concept_key(act['slot'], act['value'], aliases) != ('symptom', 'swelling')
            or act['attributes'] != ['ana factors check']):
        return False
    wording = normalize_text(unquoted_text(question)).casefold()
    return BARE_TEMPORAL_SWELLING.fullmatch(wording) is not None


def segment_limits(turn, *, student_scope=False, boundary_r10=False):
    source = turn['text'] or ''
    boundaries = LINE_END.sub(lambda match: ' ' * len(match[0]), source) if 'origem' in turn else source
    limits = split_segments(boundaries)
    if turn['speaker'] == 'student':
        if student_scope:
            limits = student_boundaries(boundaries, limits)
        if boundary_r10:
            limits = cmas_boundary_r10.student_boundaries(boundaries, limits)
    return limits


def canonical_cmas_acts(acts, aliases):
    return [dict(act, value=aliases.get(
        (act['slot'], normalize_text(act['value']).casefold()), act['value'],
    )) for act in acts]


def refine_extraction(result, aliases, *, scoped_cmas, room_organization_guard):
    before = result['atos_cmas']
    after = scoped_refinement(result['text'], canonical_cmas_acts(before, aliases)) if scoped_cmas and before else before
    if room_organization_guard:
        after = filter_room_organization(result['text'], after)
    if after != before:
        result.setdefault('atos_cmas_brutos', before)
        result['atos_cmas'] = after


def classify_segmented_turn(turn, context, turn_history, type_model, extractor, cmas_context, aliases,
                            *, cmas_terminology=None, patient_context=False, patient_segmenter=None,
                            student_scope=False, scoped_cmas=False, room_organization_guard=False,
                            boundary_r10=False, boundary_r10_joins=False, boundary_r10_patient=False,
                            boundary_override=None):
    source = turn['text'] or ''
    segments = []
    previous = None
    primitive_history = list(context) if patient_segmenter is not None and turn['speaker'] == 'patient' else None
    revised_student = boundary_r10 or boundary_r10_joins
    revised_patient = boundary_r10 or boundary_r10_patient
    limits = segment_limits(turn, student_scope=student_scope, boundary_r10=revised_student)
    if boundary_override is not None:
        limits = boundary_override(turn, limits)
    label = partial(student_type, type_model) if student_scope and turn['speaker'] == 'student' else type_model
    if revised_student and turn['speaker'] == 'student':
        label = partial(cmas_boundary_r10.student_type, label, colloquial=boundary_r10)
    for start, end in limits:
        fragment = {**turn, 'text': source[start:end]}
        type_history = list(context)
        if student_scope and turn['speaker'] == 'patient':
            type_history = patient_question_history(type_history)
        if revised_patient and turn['speaker'] == 'patient':
            type_history = cmas_boundary_r10.type_history(type_history)
        history = turn_history
        cmas_text = None
        referent = None
        if cmas_context == 'dois_trechos':
            history = type_history
        elif cmas_context in (ANCHORED_CONTEXT, COORDINATED_CONTEXT):
            history = anchored_history(turn_history, previous)
        elif (cmas_context in SAME_TURN_CONTEXTS and previous is not None
              and has_same_turn_referent(fragment['text'], previous, cmas_context)):
            history = [*turn_history[-1:], previous]
            referent = previous['text']
            if cmas_context == DURATION_CONTEXT or cmas_context in GUIDED_CONTEXTS:
                cmas_text = explicit_duration_question(fragment['text'], referent, aliases)
        infer = extractor
        if cmas_context in GUIDED_CONTEXTS and cmas_text is None:
            infer = partial(guided_cmas, extractor, aliases, referent)
        elif cmas_context == COORDINATED_CONTEXT:
            infer = partial(extract_coordinated, extractor, aliases=aliases)
        result = classify_turn(fragment, type_history, label, infer, history, cmas_text)
        if cmas_context in ATTRIBUTE_CONTEXTS:
            acts = result['atos_cmas']
            duration_referent = referent if cmas_context == EXPLICIT_DURATION_CONTEXT else None
            attribute = explicit_cmas_attribute(fragment['text'], acts, aliases, duration_referent=duration_referent)
            revised_attributes = [attribute] if attribute is not None else None
            if cmas_context in PRESENCE_CONTEXTS and bare_temporal_swelling_presence(fragment['text'], acts, aliases):
                revised_attributes = []
            if revised_attributes is not None:
                result['atos_cmas_brutos'] = acts
                result['atos_cmas'] = [dict(acts[0], attributes=revised_attributes)]
        if cmas_terminology:
            acts = result['atos_cmas']
            revised = ground_single_attribute(fragment['text'], turn_history, acts, cmas_terminology,
                                              same_turn=previous['text'] if previous else None)
            if revised != acts:
                result.setdefault('atos_cmas_brutos', acts)
                result['atos_cmas'] = revised
        if (patient_context and turn['speaker'] == 'patient'
                and result['motivos'] in ([], ['baixa_confianca_tipo'])
                and spontaneous_report(fragment['text'], type_history, result['tipo'], cmas_terminology or {})):
            result.update(tipo='relato_espontaneo', status_tipo='ok', motivos=[])
        refine_extraction(result, aliases, scoped_cmas=scoped_cmas, room_organization_guard=room_organization_guard)
        result.pop('id')
        result.pop('speaker')
        segments.append({**evidence_span(turn, start, end), **result})
        previous = context_unit(fragment)
        if previous is not None:
            context.append(previous)

    if turn['speaker'] == 'patient' and boundary_override is None:
        if patient_segmenter is not None:
            patient_history = patient_question_history(turn_history) if student_scope else turn_history
            labels_history = patient_question_history(primitive_history) if student_scope else primitive_history
            if revised_patient:
                patient_history = cmas_boundary_r10.type_history(patient_history)
                labels_history = cmas_boundary_r10.type_history(labels_history)
            segments = patient_segmenter(turn, segments, patient_history, type_model,
                                         primitive_history=labels_history)
            if revised_patient and len(limits) > 1 and not turn_history and not primitive_history:
                segments = cmas_boundary_r10.recover_opening_report(segments)
        elif patient_context:
            segments = merge_patient_reports(turn, segments)
    if not segments:
        result = classify_turn(turn, list(context), type_model, extractor)
        refine_extraction(result, aliases, scoped_cmas=scoped_cmas, room_organization_guard=room_organization_guard)
        return {**result, 'trechos': segments}

    available_acts = [segment['atos_cmas'] for segment in segments if segment['atos_cmas'] is not None]
    statuses = {segment['status_cmas'] for segment in segments}
    return {
        **{key: turn[key] for key in ('id', 'speaker', 'text')},
        'tipo': summarize_segment_types([segment['tipo'] for segment in segments]),
        'status_tipo': 'ok' if all(segment['status_tipo'] == 'ok' for segment in segments) else 'inconclusivo',
        'status_cmas': next(state for state in ('inconclusivo', 'ok', 'nao_aplicavel') if state in statuses),
        'encaminhado_cmas': any(segment['encaminhado_cmas'] for segment in segments),
        'atos_cmas': [act for acts in available_acts for act in acts] if available_acts else None,
        'itens_roteiro': [],
        'motivos': list(dict.fromkeys(reason for segment in segments for reason in segment['motivos'])),
        'trechos': segments,
    }


def merge_patient_reports(turn, segments):
    merged = []
    for segment in segments:
        if (merged and merged[-1]['tipo'] == segment['tipo'] == 'relato_espontaneo'
                and merged[-1]['status_tipo'] == segment['status_tipo'] == 'ok'):
            first = merged[-1]
            start, end = first['inicio'], segment['fim']
            merged[-1] = {**first, **evidence_span(turn, start, end), 'text': turn['text'][start:end]}
        else:
            merged.append(segment)
    return merged


def record_evidence(acts, turn_id, evidence, index, aliases=None):
    matched = set()
    aliases = aliases or {}
    for act in acts or []:
        slot, value = concept_key(act['slot'], act['value'], aliases)
        item = index.get((slot, value), index.get((slot, None)))
        if item is not None:
            item_id = item['id']
            attributes = evidence[item_id].setdefault(turn_id, set())
            attributes.update(act['attributes'])
            matched.add(item_id)
    return [item_id for item_id in evidence if item_id in matched]


def classify_dialogue(dialogue, type_model, extractor, roteiro, *, cmas_context='duas_falas', cmas_aliases=None,
                      cmas_terminology=None, patient_context=False, patient_segmenter=None, student_scope=False,
                      scoped_cmas=False, room_organization_guard=False, boundary_r10=False,
                      boundary_r10_joins=False, boundary_r10_patient=False, boundary_override=None):
    """Classifica um diálogo. O gancho experimental recebe a fala e os limites antes da inferência."""
    validate_dialogue(dialogue)
    if cmas_context not in CMAS_CONTEXTS:
        raise ValueError(f'Contexto CMAS inválido: {cmas_context}')
    if cmas_aliases is None and (cmas_context == DURATION_CONTEXT or cmas_context in GUIDED_CONTEXTS):
        cmas_aliases = load_aliases(GROUNDED_ALIASES if cmas_context in GUIDED_CONTEXTS else DURATION_ALIASES)
    cmas_aliases = cmas_aliases or {}
    index = rubric_index(roteiro, cmas_aliases)
    evidence = {item['id']: {} for item in roteiro['itens']}
    span_evidence = {item_id: [] for item_id in evidence}
    segmented = getattr(type_model, 'unit', 'turn') == 'segment'
    context = deque(maxlen=2)
    previous_turns = deque(maxlen=2)
    results = []
    for turn in dialogue['turns']:
        history = [row for row in previous_turns if row is not None]
        if segmented:
            result = classify_segmented_turn(turn, context, history, type_model, extractor, cmas_context,
                                             cmas_aliases, cmas_terminology=cmas_terminology,
                                             patient_context=patient_context, patient_segmenter=patient_segmenter,
                                             student_scope=student_scope, scoped_cmas=scoped_cmas,
                                             room_organization_guard=room_organization_guard,
                                             boundary_r10=boundary_r10, boundary_r10_joins=boundary_r10_joins,
                                             boundary_r10_patient=boundary_r10_patient, boundary_override=boundary_override)
            for segment in result['trechos']:
                segment['itens_roteiro'] = record_evidence(segment['atos_cmas'], turn['id'], evidence, index, cmas_aliases)
                for item_id in segment['itens_roteiro']:
                    span_evidence[item_id].append({
                        'fala_id': turn['id'], **evidence_span(turn, segment['inicio'], segment['fim']),
                    })
        else:
            result = classify_turn(turn, history, type_model, extractor)
            refine_extraction(result, cmas_aliases, scoped_cmas=scoped_cmas, room_organization_guard=room_organization_guard)
            record_evidence(result['atos_cmas'], turn['id'], evidence, index, cmas_aliases)
        previous_turns.append(context_unit(turn))
        if 'origem' in turn:
            result['origem'] = turn['origem']
        result['itens_roteiro'] = [item_id for item_id, turns in evidence.items() if turn['id'] in turns]
        results.append(result)

    unresolved_turn = any(row['status_cmas'] == 'inconclusivo' or row['status_tipo'] != 'ok' for row in results)
    summary = []
    for item in roteiro['itens']:
        hits = evidence[item['id']]
        found = set().union(*hits.values())
        if hits and set(item.get('attributes', [])) <= found:
            state = 'investigado'
        elif unresolved_turn:
            state = 'inconclusivo'
        else:
            state = 'parcial' if hits else 'nao_identificado'
        summary.append({'id': item['id'], 'status': state, 'evidencias': list(hits),
                        'atributos_identificados': sorted(found)})
        if segmented:
            summary[-1]['evidencias_trechos'] = span_evidence[item['id']]
    status = 'inconclusivo' if unresolved_turn else 'ok'
    output = {'dialogue_id': dialogue['dialogue_id'], 'roteiro_id': roteiro['id'],
              'status_analise': status, 'turns': results, 'resumo_roteiro': summary}
    if 'texto_original' in dialogue:
        output['texto_original'] = dialogue['texto_original']
    return output


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Chave JSON repetida')
    return result


def canonicalize_cmas_output(output, aliases):
    """Apply declared names by slot while preserving the evidence and original extraction."""
    def canonicalize(record):
        acts = record['atos_cmas']
        if not acts:
            return record
        named = canonical_cmas_acts(acts, aliases)
        if named == acts:
            return record
        return {'atos_cmas_brutos': acts, **record, 'atos_cmas': named}

    turns = []
    for turn in output['turns']:
        result = canonicalize(turn)
        if 'trechos' in turn:
            result = dict(result, trechos=[canonicalize(span) for span in turn['trechos']])
        turns.append(result)
    return dict(output, turns=turns)


def load_aliases(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_object)
    if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('concepts'), list):
        raise ValueError('Versão ou formato das equivalências inválido')
    index = {}
    for concept in data['concepts']:
        slot, identifier, aliases = concept['slot'], concept['id'], concept['aliases']
        if (slot not in SLOTS or not isinstance(identifier, str) or not normalize_text(identifier)
                or not isinstance(aliases, list) or not all(isinstance(alias, str) and normalize_text(alias)
                                                           for alias in aliases)):
            raise ValueError('Equivalência de conceito inválida')
        for alias in {normalize_text(value).casefold() for value in [identifier, *aliases]}:
            key = slot, alias
            if key in index:
                raise ValueError(f'Equivalência ambígua em {slot}: {alias}')
            index[key] = normalize_text(identifier).casefold()
    return index


def local_extractor(adapter):
    backend = None
    unavailable = False

    def extract(text, history):
        nonlocal backend, unavailable
        if unavailable:
            raise RuntimeError('Extrator CMAS indisponível')
        if backend is None:
            try:
                backend = get_extractor(adapter)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                unavailable = True
                raise RuntimeError('Falha ao carregar o extrator CMAS') from exc
        return backend(text, history)

    return extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Arquivo JSON ou texto com os papéis marcados')
    parser.add_argument('--input-format', choices=('json', 'text'), help='Padrão pela extensão do arquivo')
    parser.add_argument('--dialogue-id', help='Identificador da entrada de texto (padrão: nome do arquivo)')
    parser.add_argument('--cmas-context', choices=CMAS_CONTEXTS)
    parser.add_argument('--cmas-profile', type=Path, help='Perfil com checkpoint e contexto fixos (base do projeto se omitido)')
    parser.add_argument('--cmas-aliases', type=Path, help='Dicionário de equivalências para buscar itens do roteiro')
    parser.add_argument('--roteiro', required=True, type=Path)
    parser.add_argument('--type-model', type=Path)
    parser.add_argument('--adapter', type=Path)
    args = parser.parse_args()
    manual_config = any((args.adapter, args.type_model, args.cmas_aliases, args.cmas_context))
    if args.cmas_profile and manual_config:
        parser.error('--cmas-profile define o adaptador, o classificador, as equivalências e o contexto')
    if manual_config and (args.adapter is None or args.type_model is None):
        parser.error('a configuração manual exige --adapter e --type-model')
    try:
        with args.input.open(encoding='utf-8', newline='') as stream:
            raw = stream.read()
        uses_json = args.input.suffix.lower() == '.json' or raw.lstrip().startswith('{')
        text_input = args.input_format == 'text' or (args.input_format is None and not uses_json)
        dialogue = (parse_text_dialogue(raw, args.dialogue_id or args.input.stem) if text_input
                    else json.loads(raw, object_pairs_hook=unique_object))
        roteiro = json.loads(args.roteiro.read_text(encoding='utf-8'), object_pairs_hook=unique_object)
        validate_dialogue(dialogue)
        if not manual_config:
            from motor.cmas_profile import (
                CLASSIFICATION_BASELINE,
                inference_options,
                load_profile,
            )
            from motor.experiment_pt import candidate_extractor, pinned_model_path

            profile = load_profile(args.cmas_profile or CLASSIFICATION_BASELINE)
            aliases = load_aliases(profile['aliases'])
            rubric_index(roteiro, aliases)
            classifier = TurnTypeModel.load(profile['type_model'])
            weights = profile['weights']
            with candidate_extractor(weights.parent, weights.name, pinned_model_path()) as extractor:
                result = classify_dialogue(dialogue, classifier, extractor, roteiro,
                                           cmas_context=profile['context'], cmas_aliases=aliases,
                                           **inference_options(profile, aliases))
            if profile['canonicalize_values']:
                result = canonicalize_cmas_output(result, aliases)
        else:
            aliases = load_aliases(args.cmas_aliases) if args.cmas_aliases else None
            rubric_index(roteiro, aliases)
            classifier = TurnTypeModel.load(args.type_model)
            result = classify_dialogue(dialogue, classifier, local_extractor(str(args.adapter)), roteiro,
                                       cmas_context=args.cmas_context or 'duas_falas', cmas_aliases=aliases)
    except (KeyError, TypeError, OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(2, f'Falha ao classificar a anamnese: {exc}\n')
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == '__main__':
    main()
