from motor.cmas_concept_grounding import ground_single_attribute

ALIASES = {
    ('symptom', 'dor'): 'pain',
    ('symptom', 'dor no pulso'): 'wrist pain',
    ('symptom', 'tosse'): 'cough',
    ('symptom', 'tontura'): 'dizziness',
    ('symptom', 'dor de cabeça'): 'headache',
    ('symptom', 'coceira'): 'itching',
    ('symptom (dermatology)', 'coceira'): 'itching',
}


def act(value, *attributes, slot='symptom'):
    return {'slot': slot, 'value': value, 'attributes': list(attributes)}


def test_prefers_longest_literal_mention_in_question():
    original = [act('pain', 'duration check')]
    assert ground_single_attribute('Quanto tempo durou a dor no pulso?', [], original, ALIASES) == [
        act('wrist pain', 'duration check')
    ]
    assert original == [act('pain', 'duration check')]


def test_current_explicit_concept_beats_history():
    history = [{'speaker': 'patient', 'text': 'Mais cedo eu estava com tosse.'}]
    assert ground_single_attribute('A tontura aparece toda semana?', history,
                                   [act('cough', 'frequency check')], ALIASES) == [
        act('dizziness', 'frequency check')
    ]


def test_binds_elliptical_attribute_only_when_history_has_unique_concept():
    previous = [{'speaker': 'patient', 'text': 'Eu estava com tontura.'}]
    ambiguous = [{'speaker': 'patient', 'text': 'Eu estava com tosse e tontura.'}]
    original = [act('', 'duration check')]
    assert ground_single_attribute('Quanto tempo isso durou?', previous, original, ALIASES) == [
        act('dizziness', 'duration check')
    ]
    assert ground_single_attribute('Quanto tempo isso durou?', ambiguous, original, ALIASES) == original
    assert ground_single_attribute('Quanto tempo durou o mal-estar?', previous, original, ALIASES) == original


def test_keeps_condition_trigger_out_of_literal_concepts():
    original = [act('pain', 'location check')]
    text = 'Em que ponto dói quando você começa com tosse?'
    assert ground_single_attribute(text, [], original, ALIASES) == original


def test_leaves_multiple_concepts_and_unrelated_slots_to_extractor():
    two_acts = [act('cough', 'duration check'), act('dizziness', 'duration check')]
    assert ground_single_attribute('Quanto duram a tosse e a tontura?', [], two_acts, ALIASES) == two_acts
    medication = [act('cough syrup', 'frequency check', slot='medication')]
    assert ground_single_attribute('Com que frequência usa xarope para tosse?', [],
                                   medication, ALIASES) == medication


def test_keeps_slot_and_does_not_extract_new_acts():
    text = 'Onde aparece a coceira?'
    expect = [act('itching', 'location check', slot='symptom (dermatology)')]
    assert ground_single_attribute(text, [], [act('rash', 'location check', slot='symptom (dermatology)')],
                                   ALIASES) == expect
    assert ground_single_attribute(text, [], [], ALIASES) == []
    assert ground_single_attribute(text, [], None, ALIASES) is None


def test_ignores_quoted_mentions_and_keeps_multiple_explicit_referents_ambiguous():
    original = [act('wrist pain', 'duration check')]
    assert ground_single_attribute('Quanto tempo duraram a tosse e a tontura?', [],
                                   original, ALIASES) == original
    assert ground_single_attribute('Aqui diz “tosse”. Quanto tempo durou?', [], original, ALIASES) == original


def test_preserves_a_specific_concept_when_the_only_mention_is_generic():
    original = [act('wrist pain', 'duration check')]
    assert ground_single_attribute('Quanto tempo dura essa dor?', [], original, ALIASES) == original


def test_does_not_use_trigger_from_a_temporal_clause():
    original = [act('chest pain', 'duration check')]
    assert ground_single_attribute('Quanto tempo dura a pontada quando você está com tosse?', [],
                                   original, ALIASES) == original
    original = [act('chest pain', 'location check')]
    assert ground_single_attribute('Quando ganha tosse, em que ponto sente a pontada?', [],
                                   original, ALIASES) == original


def test_preserves_quoted_target_next_to_unquoted_trigger():
    original = [act('dizziness', 'duration check')]
    terms = {**ALIASES, ('symptom', 'cabeça girando'): 'dizziness'}
    assert ground_single_attribute('Quanto dura a “cabeça girando” depois que começa a tosse?', [],
                                   original, terms) == original


def test_rejects_multiattribute_and_competing_concept_from_other_symptom_slot():
    acts = [act('pain', 'location check', 'duration check')]
    assert ground_single_attribute('Em que ponto e por quanto tempo dá a tontura?', [],
                                   acts, ALIASES) == acts
    terms = {**ALIASES, ('symptom (dermatology)', 'urticária'): 'hives'}
    acts = [act('pain', 'frequency check')]
    assert ground_single_attribute('Com que frequência você tem tosse e urticária?', [],
                                   acts, terms) == acts


def test_explicit_same_turn_topic_can_override_previous_different_topic():
    history = [{'speaker': 'patient', 'text': 'A tosse continua.'}]
    actual = ground_single_attribute('Quantas vezes isso vem acontecendo?', history,
                                     [act('cough', 'frequency check')], ALIASES,
                                     same_turn='Voltando à dor no pulso.')
    assert actual == [act('wrist pain', 'frequency check')]


def test_recovers_antecedent_from_named_question_followed_by_short_answer():
    history = [{'speaker': 'student', 'text': 'Em que ponto fica a dor no pulso?'},
               {'speaker': 'patient', 'text': 'Do lado direito.'}]
    assert ground_single_attribute('Quantas vezes por semana você sente essa dor?', history,
                                   [act('pain', 'frequency check')], ALIASES) == [
        act('wrist pain', 'frequency check')
    ]


def test_does_not_skip_a_newer_unrecognized_report_to_use_an_old_concept():
    history = [{'speaker': 'student', 'text': 'Quando começou a tosse?'},
               {'speaker': 'patient', 'text': 'Ontem minhas pernas ficaram bambas.'}]
    original = [act('', 'duration check')]
    assert ground_single_attribute('Quanto tempo isso durou?', history, original, ALIASES) == original


def test_real_profile_terms_preserve_plain_and_record_raw_and_grounded_acts():
    from motor.anamnese import classify_dialogue, load_aliases
    from motor.data import CODE_ROOT

    text = 'Por quanto tempo durou a dor no pulso?'
    original = [act('pain', 'duration check')]
    dialogue = {'dialogue_id': 'integration', 'turns': [{'id': '1', 'speaker': 'student', 'text': text}]}
    rubric = {'id': 'test', 'itens': [{'id': 'wrist', 'slot': 'symptom', 'value': 'wrist pain'}]}

    def classify(*_):
        return 'pergunta'

    classify.unit = 'segment'
    terms = load_aliases(CODE_ROOT / 'configs/cmas_terminologia_extracao_r2.json')
    ordinary = classify_dialogue(dialogue, classify, lambda *_: original, rubric)
    enhanced = classify_dialogue(dialogue, classify, lambda *_: original, rubric, cmas_terminology=terms)
    before, after = (d['turns'][0]['trechos'][0] for d in (ordinary, enhanced))
    assert before['encaminhado_cmas'] == after['encaminhado_cmas'] is True
    assert before['atos_cmas'] == after['atos_cmas_brutos'] == original
    assert after['atos_cmas'] == [act('wrist pain', 'duration check')]
    assert after['itens_roteiro'] == ['wrist']


def test_patient_consolidation_preserves_student_input_and_patient_evidence():
    from motor.anamnese import classify_dialogue, parse_text_dialogue

    patient = 'Vim porque a dor no pulso voltou. Hoje senti de novo.'
    dialogue = parse_text_dialogue(f'Paciente: {patient}\nEstudante: Quanto tempo isso durou?', 'integration')
    observed = []

    def classify(text, speaker, history):
        if speaker == 'student':
            observed.append((text, history))
            return 'pergunta'
        return None if text.startswith('Vim porque') else 'relato_espontaneo'

    classify.unit = 'segment'
    rubric = {'id': 'test', 'itens': [{'id': 'wrist', 'slot': 'symptom'}]}
    ordinary = classify_dialogue(dialogue, classify, lambda *_: [], rubric)
    enhanced = classify_dialogue(dialogue, classify, lambda *_: [], rubric,
                                 cmas_terminology=ALIASES, patient_context=True)
    assert ordinary['turns'][1] == enhanced['turns'][1]
    assert observed[0] == observed[1]
    reports = enhanced['turns'][0]['trechos']
    assert len(reports) == 1
    assert (reports[0]['tipo'], reports[0]['text'], reports[0]['origem']) == (
        'relato_espontaneo', patient, dialogue['turns'][0]['origem'],
    )


def test_does_not_bind_the_trigger_after_an_empty_relative_time_prefix():
    text = 'Quanto tempo depois que a tosse passou começou a tontura?'
    history = [{'speaker': 'patient', 'text': 'Eu tive tosse ontem à noite.'}]
    original = [act('dizziness', 'when check')]
    assert ground_single_attribute(text, history, original, ALIASES) == original


def test_does_not_rebind_specific_model_concept_from_a_single_keyword_in_a_mixed_patient_turn():
    history = [{'speaker': 'patient', 'text': 'A perda temporária da audição passou. A tosse segue.'}]
    original = [act('hearing loss', 'duration check')]
    assert ground_single_attribute('Quanto tempo levou para passar?', history, original, ALIASES) == original


def test_patient_chief_complaint_after_an_open_question_remains_an_answer():
    from motor.cmas_concept_grounding import spontaneous_report

    history = [{'speaker': 'student', 'text': 'O que trouxe você hoje?'}]
    assert not spontaneous_report('Vim porque a tosse não passa.', history, 'resposta', ALIASES)
    assert spontaneous_report('Vim porque a tosse não passa.', [], 'resposta', ALIASES)
