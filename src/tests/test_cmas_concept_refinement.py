import json

from motor.cmas_concept_refinement import (
    example_alignment,
    refine_acts,
    refinement_messages,
)


def act(value, attribute, slot='symptom'):
    return {'slot': slot, 'value': value, 'attributes': [attribute]}


def test_rewrites_each_concept_without_moving_its_attribute():
    original = [act('pain', 'when check'), act('tingling', 'duration check')]
    corrected = refine_acts(original, '[["symptom","ankle pain"],["symptom","hand tingling"]]')
    assert corrected == [act('ankle pain', 'when check'), act('hand tingling', 'duration check')]
    assert original[0]['value'] == 'pain'


def test_invalid_refinement_keeps_original_and_cannot_create_an_act():
    original = [act('pain', 'when check')]
    for output in ('[]', '[["disease", "pain"]]', '[null]', '[["symptom", "pain", ["when check"]]]',
                   '[["symptom", "pain"],["symptom", "swelling"]]', '[["symptom", "pain\\nextra"]]'):
        assert refine_acts(original, output) is original
    assert refine_acts([], '[["symptom", "pain"]]') == []


def test_alignment_uses_known_concept_and_attributes_not_gold_order():
    previous = [act('tingling', 'duration check'), act('pain', 'when check')]
    gold = [act('ankle pain', 'when check'), act('finger tingling', 'duration check')]
    assert example_alignment(previous, gold) == [['symptom', 'finger tingling'], ['symptom', 'ankle pain']]


def test_alignment_skips_ambiguous_different_attribute_links():
    previous = [act('first', 'when check'), act('second', 'duration check')]
    gold = [act('third', 'impact check'), act('fourth', 'frequency check')]
    assert example_alignment(previous, gold) is None


def test_message_keeps_context_separate_from_the_current_question():
    question = 'E por quanto tempo?'
    previous = [{'speaker': 'patient', 'text': 'A mão tremeu.'}]
    messages = refinement_messages(question, previous, 'Sobre o tremor.', [act('tremor', 'duration check')])
    payload = json.loads(messages[-1]['content'])
    assert payload['question'] == question
    assert payload['history'] == previous
    assert payload['same_turn'] == 'Sobre o tremor.'
    assert payload['acts'] == [['symptom', 'tremor', ['duration check']]]


def test_distinct_attribute_links_reject_known_concept_swaps_and_collapses():
    original = [act('ankle pain', 'when check'), act('finger tingling', 'duration check')]
    for output in ('[["symptom","finger tingling"],["symptom","ankle pain"]]',
                   '[["symptom","ankle pain"],["symptom","ankle pain"]]'):
        assert refine_acts(original, output) is original
