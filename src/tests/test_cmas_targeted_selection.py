from motor.pilot_profiles import MIN_ATTRIBUTE_GAIN


def model(attribute, concept=.8, *, coverage=.95, gate_fp=0, clinical_fp=0):
    return {'criteria': {'coverage': {'passed': coverage >= .9}}, 'metrics': {
        'cmas': {'exact': {'attribute_micro': {'f1': attribute}, 'slot_value_micro': {'f1': concept}}},
        'gate': {'fp': gate_fp}, 'diagnostics': {'unexpected_clinical_outputs': clinical_fp},
    }}


def test_choose_checkpoint_requires_gain_and_protects_other_metrics():
    from motor.cmas_targeted_selection import choose_targeted_checkpoint

    baseline = model(.8)
    checkpoints = {250: model(.8 + MIN_ATTRIBUTE_GAIN, .8), 500: model(.85, .8),
                   750: model(.88, .78), 1000: model(.87, .8, clinical_fp=1),
                   1250: model(.87, .8, coverage=.89), 1500: model(.87, .8, gate_fp=1)}
    assert choose_targeted_checkpoint(checkpoints, baseline) == 250
    assert choose_targeted_checkpoint({250: model(.849)}, baseline) is None
