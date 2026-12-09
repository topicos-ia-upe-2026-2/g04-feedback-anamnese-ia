from copy import deepcopy
from pathlib import Path

import pytest


def row(name, *, language='pt', attrs=('ana factors check',)):
    acts = [] if attrs is None else [{'slot': 'symptom', 'value': 'cough', 'attributes': list(attrs)}]
    return {'dialogue_id': name, 'group_id': name, 'language': language, 'uid': '1', 'text': name,
            'history': [], 'acts': acts}


def test_rebalance_shares_the_budget_and_keeps_negative_and_english_examples():
    from motor.cmas_targeted_data import rebalance_rows

    english = row('English', language='en')
    negative = row('Admite pausa', attrs=None)
    multi = row('Investiguei dois atributos', attrs=('when check', 'location check'))
    replacement = row('Diga a duração do que sente', attrs=('duration check',))
    rows = [english, negative, multi, row('Fatores 1'), row('Fatores 2'), row('Fatores 3')]
    original = deepcopy(rows)
    rebalanced, removed = rebalance_rows(rows, [replacement])
    assert rows == original
    assert rebalanced[:3] == rows[:3]
    assert len(rebalanced) == len(rows) and len(removed) == 1
    assert replacement in rebalanced and removed[0] not in rebalanced
    assert rebalance_rows(rows, [replacement]) == (rebalanced, removed)


def test_rebalance_rejects_an_unknown_attribute_as_a_supplement():
    from motor.cmas_targeted_data import rebalance_rows

    with pytest.raises(ValueError, match='atributo-alvo'):
        rebalance_rows([row('Origem')], [row('Outro')])


def test_round_one_balances_native_development_and_keeps_groups_separate():
    from collections import Counter

    from motor.cmas_targeted_data import TARGETS
    from motor.experiment_pt import validate_rows
    from motor.pilot_pt import check_annotations
    from motor.segment_type import read_segment_dialogues

    examples = Path('examples/classificacao_piloto')
    development = read_segment_dialogues(examples / 'valid_atributos_r1.jsonl', allow_inconclusive=True)
    train = validate_rows(examples / 'treino_atributos_r1.jsonl')
    assert len(development) == 24 and check_annotations(development) == 144
    acts = [span['acts'] for dialogue in development for turn in dialogue['turns']
            for span in turn['trechos'] if 'acts' in span]
    assert sum(not row for row in acts) == 24
    assert Counter(attr for row in acts for act in row for attr in act['attributes']) == dict.fromkeys(TARGETS, 24)
    assert Counter(attr for row in train for act in row['acts'] for attr in act['attributes']) == dict.fromkeys(TARGETS, 30)
    assert {row['group_id'] for row in train}.isdisjoint(row['contrast_group'] for row in development)
