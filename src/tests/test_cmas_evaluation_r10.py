import pytest


def report(segmentation=.8, concept=.5, link=.4, fp=3, unwarranted=2, validity=1):
    return {
        'metrics': {'macro_f1': segmentation, 'coverage': .94, 'gate': {'precision': .94, 'recall': .96, 'fp': fp},
                    'cmas': {'valid_rate': validity, 'exact': {'slot_value_micro': {'f1': concept},
                                                             'attribute_micro': {'f1': link}}},
                    'diagnostics': {'unexpected_clinical_outputs': unwarranted}, 'unwarranted_acts': unwarranted},
        'critical': {'passed': 19, 'total': 19},
    }


def test_checkpoint_selection_requires_safe_gains_for_each_changed_stage():
    from motor.cmas_evaluation_r10 import choose

    results = {'r9': report(), 'limites': report(segmentation=.88),
               'passo75': report(concept=.52, link=.46),
               'passo150': report(concept=.54, link=.48, unwarranted=3),
               'passo75_limites': report(segmentation=.88, concept=.51, link=.45),
               'passo150_limites': report(segmentation=.91, concept=.49, link=.55)}
    chosen, checks = choose(results)
    assert chosen == 'passo75_limites'
    assert not checks['passo150']['clinical_regression']
    assert not checks['passo150_limites']['concept_regression']
    assert checks['limites']['segmentation_gain']


def test_no_checkpoint_is_eligible_if_the_only_gain_regresses_routing_or_json():
    from motor.cmas_evaluation_r10 import choose

    chosen, checks = choose({'r9': report(), 'limites': report(segmentation=.90, fp=4),
                            'passo75': report(concept=.52, link=.45, validity=.98)})
    assert chosen is None
    assert not checks['limites']['gate_regression']
    assert not checks['passo75']['json_regression']


def test_reference_partition_binds_exact_offsets_without_leaking_reference_labels():
    from motor.cmas_evaluation_r10 import reference_limits

    turn = {'id': '3', 'speaker': 'student', 'text': 'Saudação. E então?'}
    gold = {'dialogue_id': 'unit', 'turns': [
        {**turn, 'trechos': [{'inicio': 0, 'fim': 18, 'tipo': 'pergunta', 'acts': []}]},
    ]}
    oracle = reference_limits([gold])
    assert oracle(turn, [(0, 9), (10, 18)]) == [(0, 18)]
    with pytest.raises(KeyError):
        oracle({**turn, 'text': 'Outro diálogo.'}, [(0, 14)])


def test_two_stage_variant_must_improve_upon_the_same_routing_without_lora():
    from motor.cmas_evaluation_r10 import choose

    results = {'r9': report(), 'limites': report(segmentation=.89, concept=.59, link=.51),
               'passo75_limites': report(segmentation=.89, concept=.56, link=.48)}
    chosen, checks = choose(results)
    assert chosen == 'limites'
    assert not checks['passo75_limites']['extraction_gain']
