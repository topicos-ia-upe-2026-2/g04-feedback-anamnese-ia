"""A wider dialogue view for concept references and strict CMAS generation recovery."""

import json

from motor.cmas_concept_refinement import refinement_messages, refinement_requests
from motor.model import ModelOutputError, build_messages, parse_output


def contextual_requests(predictions):
    for (dialogue, turn, part), key, messages in refinement_requests(predictions):
        turns = predictions[dialogue]['turns']
        history = [{'speaker': prev['speaker'], 'text': prev['text']} for prev in turns[:turn]
                   if prev['speaker'] in ('student', 'patient') and prev['text']][-4:]
        payload = json.loads(messages[1]['content'])
        current = turns[turn]['trechos'][part]
        yield (dialogue, turn, part), key, refinement_messages(
            current['text'], history, payload['same_turn'], current['atos_cmas'],
        )


def repair_message(text, history):
    system, user = build_messages(text, history)
    system['content'] += (' Produce syntactically strict JSON that can be parsed without repair. '
                          'Each object must have exactly the three fields slot, value and attributes, '
                          'where attributes is a list of allowed strings. Do not include Markdown or reasoning.')
    return [system, user]


def valid_repair(raw):
    try:
        return parse_output(raw)
    except ModelOutputError:
        return None


def retry_invalid(generator, backend, messages, max_tokens, batch_size):
    original = generator(backend, messages, max_tokens, batch_size)
    indices, prompts = [], []
    for index, (request, raw) in enumerate(zip(messages, original, strict=True)):
        if valid_repair(raw) is None:
            payload = json.loads(request[1]['content'])
            if 'current_doctor_turn' in payload:
                indices.append(index)
                prompts.append(repair_message(payload['current_doctor_turn'], payload['history']))
    if not prompts:
        return original, 0, 0
    repaired = generator(backend, prompts, max_tokens, batch_size)
    accepted = 0
    for index, raw in zip(indices, repaired, strict=True):
        if valid_repair(raw) is not None:
            original[index] = raw
            accepted += 1
    return original, len(prompts), accepted
