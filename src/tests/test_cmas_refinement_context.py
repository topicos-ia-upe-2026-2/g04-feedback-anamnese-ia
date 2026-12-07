import json

from motor.cmas_refinement_context import (
    contextual_requests,
    repair_message,
    retry_invalid,
    valid_repair,
)


def test_adds_recent_disambiguation_without_exposing_annotated_data():
    question = 'Por quanto tempo?'
    labels = ['Ombro direito.', 'A dor aparece ao levantar.', 'Em que ponto do ombro?', 'Na parte de cima.']
    turns = [{'id': str(i), 'text': text, 'speaker': 'patient' if i % 2 else 'student', 'trechos': []}
             for i, text in enumerate(labels, 1)]
    turns.append({'id': '5', 'text': question, 'speaker': 'student', 'trechos': [
        {'inicio': 0, 'fim': len(question), 'text': question, 'status_cmas': 'ok',
         'atos_cmas': [{'slot': 'symptom', 'value': 'pain', 'attributes': ['duration check']}],
         'acts': ['annotation is never sent to the model']},
    ]})
    [(_, _, messages)] = contextual_requests([{'dialogue_id': 'one', 'turns': turns}])
    payload = json.loads(messages[1]['content'])
    assert [turn['text'] for turn in payload['history']] == labels
    assert payload['question'] == question
    assert 'annotation' not in messages[1]['content']


def test_cmas_repair_only_accepts_strict_validated_output():
    assert valid_repair('I think []') is None
    assert valid_repair('[{"slot":"invented","value":"","attributes":[]}]') is None
    assert valid_repair('[]') == []
    output = '[{"slot":"symptom","value":"pain","attributes":["duration check"]}]'
    assert valid_repair(output) == json.loads(output)


def test_recovery_prompt_keeps_the_exact_question_and_known_categories():
    question = 'Quanto tempo durou a dor?'
    messages = repair_message(question, [{'speaker': 'patient', 'text': 'Foi no pulso.'}])
    assert json.loads(messages[1]['content'])['current_doctor_turn'] == question
    assert 'status check' in messages[0]['content']
    assert 'strict JSON' in messages[0]['content']


def test_only_retries_invalid_outputs_and_keeps_failures_explicit():
    messages = [repair_message(text, []) for text in ('Já tomou?', 'Qual a dose?', 'Quanto durou?')]
    calls = []

    def generate(backend, requests, max_tokens, batch_size):
        calls.append(requests)
        return ['[]', '[', 'unreadable'] if len(calls) == 1 else ['[]', '{']

    result, attempted, accepted = retry_invalid(generate, None, messages, 96, 4)
    assert (result, attempted, accepted) == (['[]', '[]', 'unreadable'], 2, 1)
    assert [json.loads(request[1]['content'])['current_doctor_turn'] for request in calls[1]] == [
        'Qual a dose?', 'Quanto durou?',
    ]
