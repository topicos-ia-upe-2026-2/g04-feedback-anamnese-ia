from motor.cmas_refinement_scope import scoped_refinement


def act(slot, value, attribute):
    return {'slot': slot, 'value': value, 'attributes': [attribute]}


def test_secondary_condition_cannot_rename_the_primary_concept():
    original = [act('symptom', 'nausea', 'when check'), act('symptom', 'tingling', 'duration check')]
    text = 'Em que horário a náusea piora após a diarreia e por quanto tempo dura o formigamento no pé?'
    assert scoped_refinement(text, original) == original


def test_unspecified_destination_concept_does_not_become_a_travel_label():
    original = [act('travel', '', 'destination check')]
    assert scoped_refinement('Qual é o endereço novo?', original) == original


def test_condition_after_a_question_does_not_fill_an_unnamed_drug():
    original = [act('medication', '', 'when check')]
    assert scoped_refinement('A que horas apareceu a tontura após a metformina?', original) == original


def test_retains_the_test_date_asked_after_a_presence_phrase():
    original = [act('medical test', 'spirometry', 'when check')]
    assert scoped_refinement('Você já fez espirometria em que data?', original) == original


def test_anatomical_place_is_not_a_facility_question():
    original = [act('medical test', 'x-ray', 'location check')]
    assert scoped_refinement('Em que lugar do corpo foi feita a radiografia?', original) == original


def test_two_coordinated_body_sites_are_not_one_buried_site():
    original = [act('symptom', 'pain', 'duration check')]
    assert scoped_refinement('Por quanto tempo durou a dor no punho e no cotovelo?', original) == original
