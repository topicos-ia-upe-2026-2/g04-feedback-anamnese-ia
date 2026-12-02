def test_recommendation_keeps_semantic_gains_and_uses_exact_scores_for_selection():
    from motor.cmas_duration_training import select_checkpoints

    def measured(exact_concept, exact_attribute, equivalent_attribute=1.0, valid=1.0):
        return {
            'gate': {'tp': 32, 'fp': 0, 'fn': 0},
            'cmas': {'valid_rate': valid,
                     'exact': {'slot_value_micro': {'f1': exact_concept},
                               'attribute_micro': {'f1': exact_attribute}},
                     'equivalent': {'slot_value_micro': {'f1': 1.0},
                                    'attribute_micro': {'f1': equivalent_attribute}}},
        }

    control = measured(0.633, 0.625)
    checkpoints = {
        600: measured(0.730, 0.800, equivalent_attribute=0.900),
        700: measured(0.633, 0.650),
        800: measured(0.800, 0.850, valid=0.95),
        900: measured(0.600, 0.680),
        1000: measured(0.700, 0.650),
    }

    assert select_checkpoints(checkpoints, control, 0.99) == (600, 1000)
    assert select_checkpoints({600: checkpoints[600]}, control, 0.99) == (600, None)
    assert select_checkpoints({700: control}, control, 0.99) == (700, None)
