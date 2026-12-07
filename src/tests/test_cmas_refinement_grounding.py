from motor.cmas_refinement_grounding import ground_explicit_name


def act(value, slot='symptom', attr='frequency check'):
    return {'slot': slot, 'value': value, 'attributes': [attr]}


def test_normalizes_a_named_concept_without_moving_its_attribute():
    acts = [act('sputum')]
    assert ground_explicit_name('Em quantos dias você viu sangue no catarro?', acts) == [act('hemoptysis')]


def test_uses_direct_anatomical_anchor_for_a_generic_extraction():
    assert ground_explicit_name('Onde exatamente no antebraço você sentiu o formigamento?', [act('tingling')]) == [
        act('forearm tingling'),
    ]


def test_keeps_distinct_concepts_and_quoted_context_separate():
    original = [act('tingling')]
    assert ground_explicit_name('Com que frequência vem diarreia e formigamento?', original) is original
    assert ground_explicit_name('Ele disse “diarreia”. Com que frequência vem?', original) is original


def test_does_not_read_a_supplemental_mention_as_the_asked_concept():
    original = [act('cough')]
    assert ground_explicit_name('A tosse piorou depois que teve diarreia?', original) is original


def test_does_not_treat_a_named_medicine_as_the_question_target_when_it_is_background():
    original = [act('paracetamol', slot='medication')]
    text = 'Você tomou paracetamol porque acabou o salbutamol?'
    assert ground_explicit_name(text, original) is original


def test_does_not_strip_the_site_from_a_specific_ultrasound():
    original = [act('hip ultrasound', slot='medical test')]
    assert ground_explicit_name('Em que mês foi feito o ultrassom do quadril?', original) is original


def test_refines_two_different_concepts_by_their_explicit_attribute_cues():
    acts = [act('pain', attr='duration check'), act('prednisolone drops', 'medication', 'frequency check')]
    question = 'Por quanto tempo ficou a dor no punho e quantas vezes você usou a prednisolona?'
    assert ground_explicit_name(question, acts) == [
        act('wrist pain', attr='duration check'), act('prednisolone', 'medication', 'frequency check'),
    ]


def test_keeps_the_attribute_link_if_the_coordinated_cues_are_ambiguous():
    acts = [act('pain', attr='duration check'), act('prednisolone drops', 'medication', 'frequency check')]
    question = 'Por quanto tempo ficou a dor no punho ou quantas vezes você usou a prednisolona?'
    assert ground_explicit_name(question, acts) is acts
