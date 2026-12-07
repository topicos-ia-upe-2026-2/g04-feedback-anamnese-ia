from motor.anamnese import classify_dialogue


def result(text, scoped):
    dialogue = {'dialogue_id': 'request', 'turns': [{'id': '1', 'speaker': 'student', 'text': text}]}

    def classifier(wording, *_):
        return 'pergunta' if '?' in wording else 'outra_fala'

    classifier.unit = 'segment'
    calls = []
    summary = {'id': 'demo', 'itens': [{'id': 's', 'slot': 'symptom'}]}
    output = classify_dialogue(dialogue, classifier, lambda prompt, _: calls.append(prompt) or [],
                               summary, student_scope=scoped)
    return output['turns'][0]['trechos'], calls


def test_conditional_permission_preamble_is_part_of_the_same_question():
    text = 'Se estiver de acordo, posso fazer algumas perguntas agora?'
    legacy, _ = result(text, False)
    revised, calls = result(text, True)
    assert len(legacy) == 2
    assert [(part['inicio'], part['fim'], part['tipo']) for part in revised] == [(0, len(text), 'pergunta')]
    assert calls == [text]


def test_indication_of_a_symptom_is_an_information_request():
    text = 'Aponte onde a pele coça.'
    spans, calls = result(text, True)
    assert spans[0]['tipo'] == 'pergunta'
    assert calls == [text]


def test_unrelated_instruction_and_separate_transition_keep_their_function():
    command, called = result('Aponte o lápis para a ficha.', True)
    assert command[0]['tipo'] == 'outra_fala' and not called
    parts, calls = result('Separei sua ficha, posso falar com você?', True)
    assert len(parts) == 2
    assert [p['tipo'] for p in parts] == ['outra_fala', 'pergunta']
    assert calls == ['posso falar com você?']


def test_indirect_question_carries_its_function_into_next_patient_context():
    dialogue = {'dialogue_id':'request','turns':[
        {'id':'1','speaker':'student','text':'Aponte onde a pele coça.'},
        {'id':'2','speaker':'patient','text':'Perto do cotovelo.'},
        {'id':'3','speaker':'student','text':'Quando começou?'},
    ]}
    clinician_history = []

    def classifier(text, speaker, history):
        if speaker == 'patient':
            return 'resposta' if history[-1]['text'].startswith('Mostre onde ') else 'relato_espontaneo'
        clinician_history.append(history)
        return 'pergunta'

    classifier.unit = 'segment'
    requests = []
    out = classify_dialogue(
        dialogue, classifier, lambda text, history: requests.append((text, history)) or [],
        {'id':'scope','itens':[{'id':'s','slot':'symptom'}]}, student_scope=True,
    )
    assert out['turns'][1]['trechos'][0]['tipo'] == 'resposta'
    assert requests[-1][1][0]['text'] == 'Aponte onde a pele coça.'
    assert clinician_history[-1][0]['text'] == 'Aponte onde a pele coça.'
