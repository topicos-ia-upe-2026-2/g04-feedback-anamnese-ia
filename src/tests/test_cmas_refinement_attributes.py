from motor.cmas_refinement_attributes import refine_explicit_attribute


def act(slot='symptom', value='knee pain', attributes=None):
    return {'slot': slot, 'value': value, 'attributes': attributes or []}


def test_corrects_clinic_location_without_changing_the_test_name():
    acts = [act('medical test', 'renal ultrasound', ['location check'])]
    assert refine_explicit_attribute('Em qual clínica fizeram o ultrassom?', acts) == [
        act('medical test', 'renal ultrasound', ['where check']),
    ]


def test_adds_explicit_test_value_to_the_single_requested_concept():
    acts = [act('medical test', 'temperature measurement')]
    result = refine_explicit_attribute('Se chegou a medir, diga qual valor apareceu.', acts)
    assert result == [act('medical test', 'temperature measurement', ['value check'])]


def test_does_not_collapse_two_requested_attributes():
    acts = [act(attributes=['when check', 'duration check'])]
    question = 'Quando começou a dor e por quanto tempo ficou forte?'
    assert refine_explicit_attribute(question, acts) is acts


def test_does_not_treat_timing_of_a_background_event_as_the_requested_attribute():
    acts = [act('medical test', 'renal ultrasound')]
    question = 'Você fez o ultrassom antes de sair, por quanto tempo tiver esperado?'
    assert refine_explicit_attribute(question, acts) is acts


def test_duration_requires_a_duration_wording_and_preserves_anchored_concept():
    acts = [act(attributes=['since when check'])]
    question = 'Por quanto tempo durou a dor do joelho?'
    assert refine_explicit_attribute(question, acts) == [act(attributes=['duration check'])]
