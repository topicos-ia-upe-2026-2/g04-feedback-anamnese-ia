from motor.cmas_concept_composition import compose_explicit_concept


def part(text, value, slot='symptom', attribute='when check'):
    return compose_explicit_concept(text, [{'slot': slot, 'value': value, 'attributes': [attribute]}])


def test_composes_a_previously_unseen_symptom_and_anatomy():
    [act] = part('Desde quando começou a dormência no antebraço?', 'numbness', attribute='since when check')
    assert act == {'slot': 'symptom', 'value': 'forearm numbness', 'attributes': ['since when check']}


def test_prefers_the_part_qualified_by_the_question():
    [act] = part('Em que ponto da panturrilha você sente a queimação?', 'burning sensation')
    assert act['value'] == 'calf burning'


def test_keeps_the_canonical_test_without_its_anatomical_modifier():
    [act] = part('Em que mês fez raio-X do ombro?', 'shoulder x-ray', slot='medical test')
    assert act['value'] == 'x-ray'


def test_does_not_choose_between_two_referenced_clinical_concepts():
    [act] = part('Por quanto tempo teve formigamento nos dedos e dor no ombro?', 'tingling')
    assert act['value'] == 'tingling'


def test_does_not_use_anatomy_from_an_unrelated_condition():
    [act] = part('Quanto tempo dura o formigamento depois que bate o cotovelo?', 'tingling')
    assert act['value'] == 'tingling'


def test_does_not_rewrite_a_named_noncompositional_symptom():
    [act] = part('Onde dói quando você come, atrás do peito?', 'painful swallowing')
    assert act['value'] == 'painful swallowing'


def test_does_not_select_one_site_for_a_coordinated_location():
    [act] = part('Quanto tempo durou a dor no punho e no cotovelo?', 'pain')
    assert act['value'] == 'pain'


def test_does_not_extract_a_symptom_from_a_causal_aside():
    [act] = part('Você aumentou a dose, já que sentiu dor no peito?', 'pain')
    assert act['value'] == 'pain'
