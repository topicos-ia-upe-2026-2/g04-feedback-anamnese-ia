from motor.cmas_administrative_scope import filter_room_organization


def test_keeps_the_question_but_drops_a_false_visual_test_on_lighting_for_paperwork():
    acts = [{'slot': 'medical test', 'value': 'visual acuity test', 'attributes': []}]
    assert filter_room_organization('Posso acender a luminária para ler o formulário?', acts) == []


def test_drops_false_habit_when_request_is_about_an_object_in_the_room():
    acts = [{'slot': 'habit', 'value': 'smoking', 'attributes': ['where check']}]
    assert filter_room_organization('Poderia mostrar onde fica o cinzeiro que está nesta bancada?', acts) == []


def test_preserves_a_clinical_request_and_a_permission_to_examine():
    acts = [{'slot': 'medical test', 'value': 'eye examination', 'attributes': []}]
    for question in ('Posso acender a luz para verificar a pupila?',
                     'Posso ligar a luminária para ler o formulário e você me mostra onde sente a dor?'):
        assert filter_room_organization(question, acts) is acts


def test_preserves_questions_about_patient_behavior_outside_the_room():
    acts = [{'slot': 'habit', 'value': 'smoking', 'attributes': ['where check']}]
    assert filter_room_organization('Pode me dizer onde costuma fumar quando está em casa?', acts) is acts


def test_accepts_the_colloquial_pra_gente_in_a_room_request():
    acts = [{'slot': 'medical test', 'value': 'visual acuity test', 'attributes': []}]
    assert filter_room_organization('Podemos ligar a lâmpada pra gente enxergar a ficha melhor?', acts) == []
