from pathlib import Path

import pytest


def test_r10_uses_only_odd_families_in_both_opened_blocks():
    from motor.cmas_link_training_r10 import split_open

    dialogues = [
        {'dialogue_id': f'dev-r9-{block}-{index:02}-fixture', 'contrast_group': f'{block}-{index:02}'}
        for block in 'ab' for index in (1, 2)
    ]
    opened, held = split_open(dialogues)
    assert [row['contrast_group'] for row in opened] == ['a-01', 'b-01']
    assert [row['contrast_group'] for row in held] == ['a-02', 'b-02']
    with pytest.raises(ValueError, match='família'):
        split_open([dialogues[0], dict(dialogues[1], contrast_group='a-01')])


def test_r10_rehearsal_excludes_questions_and_never_repeats_a_family():
    from motor.cmas_link_training_r10 import unique_families

    def row(group, text):
        return {'group_id': group, 'text': text}

    source = [row('blocked', 'Pergunta nova?'), row('1', 'Pode assinar a ficha?'),
              row('1', 'Devo anotar algo?'), row('1', 'Cadê a folha?'),
              row('2', 'DEVO anotar algo!'), row('2', 'Em qual folha escrevo?')]
    taken = list(unique_families(source, blocked_groups={'blocked'}, excluded_text=['PODE assinar a ficha.']))
    assert taken == [row('1', 'Devo anotar algo?'), row('2', 'Em qual folha escrevo?')]


def test_r10_records_gold_source_offset_difference_and_preserves_anchored_history():
    from motor.cmas_contextual_training import training_rows
    from motor.cmas_link_training_r10 import gold_source_offsets

    student = 'Tem febre? E em qual ponto do queixo arde?'
    dialogue = {'dialogue_id': 'scope', 'contrast_group': 'scope', 'turns': [
        {'id': '1', 'speaker': 'patient', 'text': 'Comentei da ardência no queixo.', 'trechos': []},
        {'id': '2', 'speaker': 'student', 'text': student, 'trechos': [
            {'inicio': 0, 'fim': len(student), 'acts': [
                {'slot': 'symptom', 'value': 'fever', 'attributes': []},
                {'slot': 'symptom', 'value': 'chin burning', 'attributes': ['location check']},
            ]},
        ]},
    ]}
    row, = training_rows([dialogue], {}, student_scope=True)
    assert row['text'] == student
    assert row['history'] == [{'speaker': 'patient', 'text': 'Comentei da ardência no queixo.'}]
    difference, = gold_source_offsets([dialogue], [row])
    assert difference['gold'] == [0, len(student)]
    assert difference['source'] == [[0, 10], [11, len(student)]]


def test_r10_contrasts_exercise_strict_targets_and_administrative_blanks():
    from motor.cmas_link_training_r10 import contrast_rows

    rows = list(contrast_rows(Path('configs/cmas_contrastes_r10.json'), {}))
    assert len({row['group_id'] for row in rows}) == len(rows) == 100
    annotated = {row['group_id']: row for row in rows}
    assert annotated['contraste-r10-punho-gancho']['acts'] == [
        {'slot': 'symptom', 'value': 'ulnar wrist pain', 'attributes': ['duration check']},
    ]
    assert annotated['contraste-r10-pasta-azul']['acts'] == []
    assert annotated['contraste-r10-pasta-azul']['history'] == [
        {'speaker': 'patient', 'text': 'Depois do jantar fiquei com queimação atrás do osso do peito.'},
    ]
    assert annotated['contraste-r10-dedo-cotovelo']['acts'] == [
        {'slot': 'symptom', 'value': 'little finger numbness', 'attributes': ['since when check']},
        {'slot': 'symptom', 'value': 'elbow pain', 'attributes': ['frequency check']},
    ]
