from motor.anamnese import ANCHORED_CONTEXT, classify_dialogue
from motor.cmas_contextual_training import training_rows


def make_turn(identifier, speaker, text, questions=()):
    spans = []
    start = 0
    for question, acts in questions:
        left = text.index(question, start)
        right = left + len(question)
        spans.append({'inicio': left, 'fim': right, 'tipo': 'pergunta', 'acts': acts})
        start = right
    return {'id': identifier, 'speaker': speaker, 'text': text, 'trechos': spans}


def test_uses_the_same_prior_fragment_for_training_and_runtime():
    acts = [
        {'slot': 'symptom', 'value': 'tinnitus', 'attributes': ['duration check']},
        {'slot': 'symptom', 'value': 'dizziness', 'attributes': ['frequency check']},
    ]
    question = 'Quanto dura o zumbido e quantas vezes fica tonto?'
    turns = [
        make_turn('1', 'student', 'Conte o que incomoda.'),
        make_turn('2', 'patient', 'Ouço um apito e fico tonto.'),
        make_turn('3', 'student', f'Vamos falar desses dois sintomas. {question}', [(question, acts)]),
    ]
    d = {'dialogue_id': 'train', 'contrast_group': 'train-family', 'turns': turns}

    def type_model(text, speaker, history):
        return 'pergunta' if text == question and speaker == 'student' else 'outra_fala'

    type_model.unit = 'segment'
    calls = []

    def extract(text, history):
        calls.append((text, history))
        return acts

    aliased = {('symptom', 'tinnitus'): 'tinnitus'}
    rows = list(training_rows([d], aliased))
    rubric = {'id': 'test', 'itens': [{'id': 'symptom', 'slot': 'symptom'}]}
    classify_dialogue(d, type_model, extract, rubric, cmas_context=ANCHORED_CONTEXT)
    assert calls == [(rows[0]['text'], rows[0]['history'])]
    assert [t['text'] for t in calls[0][1]] == ['Ouço um apito e fico tonto.', 'Vamos falar desses dois sintomas.']
    assert rows[0]['acts'] == acts and rows[0]['group_id'] == 'train-family'


def test_keeps_empty_questions_and_uses_original_transcript_for_context():
    question = 'Posso abrir a porta?'
    previous = dict(make_turn('1', 'student', 'Pode.'), source_role='patient')
    current = dict(make_turn('2', 'student', question, [(question, [])]), source_role='student')
    d = {'dialogue_id': 'new', 'contrast_group': 'new-family', 'turns': [previous, current]}
    row, = training_rows([d], {})
    assert row['acts'] == []
    assert row['history'] == [{'speaker': 'patient', 'text': 'Pode.'}]


def test_patient_segmenter_runs_after_raw_fragments_enter_student_history():
    from motor.anamnese import evidence_span, parse_text_dialogue

    patient = 'Sim, pela manhã. Geralmente antes do almoço.'
    d = parse_text_dialogue(f'Estudante: Quando aconteceu?\nPaciente: {patient}\nEstudante: E à noite?', 'seg')
    observed = []

    def type_model(text, speaker, history):
        if speaker == 'student':
            observed.append(list(history))
            return 'pergunta'
        return 'resposta'

    type_model.unit = 'segment'

    def segmenter(turn, parts, previous, classifier, *, primitive_history):
        assert classifier is type_model and len(parts) == 2
        assert previous[-1] == {'speaker': 'student', 'text': 'Quando aconteceu?'}
        assert primitive_history == previous
        return [{**parts[0], **evidence_span(turn, 0, len(patient)), 'text': patient}]

    rubric = {'id': 'test', 'itens': [{'id': 's', 'slot': 'symptom'}]}
    output = classify_dialogue(d, type_model, lambda *_: [], rubric, patient_segmenter=segmenter)
    span, = output['turns'][1]['trechos']
    assert span['text'] == patient and span['fim'] == len(patient)
    assert span['origem'] == d['turns'][1]['origem']
    assert observed[-1] == [
        {'speaker': 'patient', 'text': 'Sim, pela manhã.'},
        {'speaker': 'patient', 'text': 'Geralmente antes do almoço.'},
    ]
