import pytest

from motor.cmas_coordination import extract_coordinated


def symptom(value, *attrs):
    return {'slot': 'symptom', 'value': value, 'attributes': list(attrs)}


def test_associates_different_attributes_to_their_own_concepts():
    text = 'Desde quando ouve zumbido e com que frequência se sente tonta?'
    replies = {
        'Desde quando ouve zumbido?': [symptom('tinnitus', 'since when check')],
        'com que frequência se sente tonta?': [symptom('dizziness', 'frequency check')],
    }
    history = [{'speaker': 'patient', 'text': 'Tenho tontura e zumbido.'}]
    assert extract_coordinated(lambda word, past: replies[word], text, history) == [
        symptom('tinnitus', 'since when check'), symptom('dizziness', 'frequency check'),
    ]


def test_coalesces_attributes_of_the_same_concept_without_changing_order():
    text = 'Desde quando tem tosse e por quanto tempo dura cada crise?'
    replies = {
        'Desde quando tem tosse?': [symptom('cough', 'since when check')],
        'por quanto tempo dura cada crise?': [symptom('cough', 'duration check')],
    }
    assert extract_coordinated(lambda word, _: replies[word], text, []) == [
        symptom('cough', 'since when check', 'duration check'),
    ]


def test_keeps_joint_question_if_either_branch_disagrees_with_its_cue():
    text = 'A que horas bateu a tontura e quanto tempo durou o zumbido?'
    whole = [symptom('dizziness', 'when check')]
    replies = {
        'A que horas bateu a tontura?': whole,
        'quanto tempo durou o zumbido?': [symptom('tinnitus', 'when check')],
        text: whole,
    }
    assert extract_coordinated(lambda word, _: replies[word], text, []) == whole


@pytest.mark.parametrize('text', (
        'Quanto tempo durou a tontura ou com que frequência ela aparece?',
        'Se voltar a tontura e quanto tempo dura a tosse?',
        'Ele disse “quanto tempo durou o zumbido” e com que frequência você escuta esse ruído?',
        'Quanto tempo dura a tontura quando a tosse começa e com que frequência descansa?',
        'Quanto duraram a tosse e a tontura?',
))
def test_does_not_split_alternatives_quotes_or_conditionals(text):
    calls = []
    result = extract_coordinated(lambda word, _: calls.append(word) or [], text, [])
    assert result == [] and calls == [text]


def test_earliest_current_clause_requires_its_own_attribute_cue():
    text = 'Você tosse e com que frequência sente tontura?'
    calls = []
    extract_coordinated(lambda word, _: calls.append(word) or [], text, [])
    assert calls == [text]


def test_collects_both_possible_prompts_even_when_extractor_returns_no_acts():
    text = 'Desde quando ouve zumbido e com que frequência se sente tonta?'
    calls = []

    def collect(question, context):
        calls.append((question, context))
        return []

    extract_coordinated(collect, text, [])
    assert [query for query, _ in calls] == [
        'Desde quando ouve zumbido?', 'com que frequência se sente tonta?', text,
    ]
    assert calls[1][1] == [{'speaker': 'student', 'text': 'Desde quando ouve zumbido?'}]


def test_two_names_from_the_same_scored_concept_keep_both_attributes():
    question = 'Desde quando sente falta de ar e quanto tempo ela dura?'
    replies = {
        'Desde quando sente falta de ar?': [symptom('dyspnea', 'since when check')],
        'quanto tempo ela dura?': [symptom('shortness of breath', 'duration check')],
    }
    aliases = {('symptom', 'dyspnea'): 'shortness of breath'}
    assert extract_coordinated(lambda text, _: replies[text], question, [], aliases=aliases) == [
        symptom('dyspnea', 'since when check', 'duration check'),
    ]


def test_prediction_batch_replays_the_same_coordinated_extraction_as_sequential(monkeypatch, tmp_path):
    import json
    from contextlib import contextmanager

    from motor import pilot_pt
    from motor.anamnese import COORDINATED_CONTEXT

    question = 'Desde quando ouve zumbido e com que frequência se sente tonta?'
    rows = [{'dialogue_id':'comparison','turns':[{'id':'1','speaker':'student','text':question}]}]
    replies = {
        'Desde quando ouve zumbido?':[symptom('tinnitus','since when check')],
        'com que frequência se sente tonta?':[symptom('dizziness','frequency check')],
        question:[symptom('tinnitus','since when check')],
    }

    def classifier(*_):
        return 'pergunta'

    classifier.unit = 'segment'

    @contextmanager
    def backend(*_):
        yield object()

    def generate(_, prompts, max_tokens, batch_size):
        assert max_tokens == 192 and batch_size == 2
        data = [json.loads(message[-1]['content']) for message in prompts]
        assert {row['current_doctor_turn'] for row in data} == replies.keys()
        return [json.dumps(replies[row['current_doctor_turn']]) for row in data]

    monkeypatch.setattr(pilot_pt, 'candidate_extractor', backend)
    monkeypatch.setattr(pilot_pt, 'generate_batch', generate)
    result, _ = pilot_pt.predict_validation_checkpoint(tmp_path/'adapters.safetensors',
        {'r4':(classifier,COORDINATED_CONTEXT)}, rows, 'mock model', 2)
    sequential, _ = pilot_pt.predict_dialogues(rows,classifier,lambda text, _: replies[text],COORDINATED_CONTEXT)
    assert result['r4'] == sequential
    assert sequential[0]['turns'][0]['atos_cmas'] == [
        symptom('tinnitus','since when check'),symptom('dizziness','frequency check'),
    ]

