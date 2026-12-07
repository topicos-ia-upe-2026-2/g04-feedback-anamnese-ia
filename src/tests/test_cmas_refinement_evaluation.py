from motor.cmas_refinement_evaluation import distinct_attributes


def test_missing_multi_act_span_counts_as_false_negatives():
    gold = [{'dialogue_id': 'one', 'turns': [{'id': '1', 'speaker': 'student', 'text': 'Coça? Onde dói?',
             'trechos': [{'inicio': 0, 'fim': 16, 'tipo': 'pergunta', 'acts': [
                 {'slot': 'symptom', 'value': 'itching', 'attributes': ['when check']},
                 {'slot': 'symptom', 'value': 'pain', 'attributes': ['location check']},
             ]}]}]}]
    prediction = [{'dialogue_id': 'one', 'turns': [{'id': '1', 'speaker': 'student', 'text': 'Coça? Onde dói?',
                   'trechos': [{'inicio': 0, 'fim': 5, 'tipo': 'pergunta', 'atos_cmas': []}]}]}]
    scores = distinct_attributes(gold, prediction, {})
    assert scores['attribute_micro']['fn'] == 2
    assert scores['exact_questions'] == 0
