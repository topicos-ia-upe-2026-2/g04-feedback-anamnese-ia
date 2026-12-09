import json
from collections import Counter

import pytest

from motor import feedback_cases as cases


@pytest.fixture(scope='module')
def generated():
    return cases.generate()


def student_texts(rows, partition):
    return {cases.normalized(turn['text']) for row in rows if row['particao'] == partition
            for turn in row['turns'] if turn['speaker'] == 'student' and 'qualidade' not in turn}


def test_generation_is_deterministic(generated):
    again = cases.generate()
    assert json.dumps(generated, sort_keys=True, ensure_ascii=False) == json.dumps(again, sort_keys=True,
                                                                                   ensure_ascii=False)


def test_pools_are_disjoint_between_partitions():
    pools = cases.pools()
    for name in pools['treino']:
        seen = [set(map(repr, pools[partition][name])) for partition in cases.PARTICOES]
        assert all(seen), name
        assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), name


def test_student_phrasings_do_not_leak_between_partitions(generated):
    rows, _ = generated
    texts = {partition: student_texts(rows, partition) for partition in cases.PARTICOES}
    assert not texts['treino'] & texts['teste']
    assert not texts['treino'] & texts['validacao']
    assert not texts['validacao'] & texts['teste']
    assert len(texts['treino']) > 150


def test_references_pass_the_evaluator_validation(generated):
    rows, references = generated
    cases.validate(rows, references)
    assert len(rows) == 240 and references.keys() == {row['dialogue_id'] for row in rows}


def test_training_labels_cover_every_level(generated):
    rows, references = generated
    counts = Counter()
    for row in rows:
        if row['particao'] == 'treino':
            for criterion, value in references[row['dialogue_id']].items():
                counts[criterion, value['estado'], value['nivel']] += 1
    for criterion in cases.CRITERIOS:
        assert counts[criterion, 'abordado', 2] >= 10, criterion
        assert counts[criterion, 'abordado', 3] >= 10, criterion
    for criterion in set(cases.CRITERIOS) - {'escuta_clareza'}:
        assert counts[criterion, 'ausente', 0] >= 1, criterion
    for criterion in ('abertura', 'encerramento', 'sintomas_associados', 'progressao', 'escuta_clareza'):
        assert counts[criterion, 'parcial', 1] >= 10, criterion


def test_spontaneous_report_without_follow_up_is_an_omission(generated):
    rows, references = generated
    found = 0
    for row in rows:
        target = references[row['dialogue_id']]
        complete = row['transcricao_completa'] and not any('qualidade' in turn for turn in row['turns'])
        if complete and row['plano']['alergias'] == 'espontaneo':
            assert target['alergias']['estado'] == 'ausente'
            assert target['alergias']['justificativa'] in cases.JUSTIFICATIVAS['alergias', 'lacuna_espontaneo']
            found += 1
        if complete and row['plano']['alergias'] == 'confirma':
            assert target['alergias']['estado'] == 'abordado'
    assert found >= 3


def test_question_about_other_symptom_timing_does_not_credit_cough(generated):
    rows, references = generated
    checked = 0
    for row in rows:
        target = references[row['dialogue_id']]
        for criterion in ('hda_inicio', 'hda_duracao'):
            if target[criterion]['justificativa'] in cases.JUSTIFICATIVAS[criterion, 'lacuna_outro']:
                assert target[criterion]['estado'] in ('ausente', 'inconclusivo')
                assert target['sintomas_associados']['estado'] == 'abordado'
                checked += 1
    assert checked >= 5


def test_inaudible_turn_blocks_omissions(generated):
    rows, references = generated
    noisy = [row for row in rows if any(turn.get('qualidade') for turn in row['turns'])]
    assert noisy
    for row in noisy:
        for criterion, value in references[row['dialogue_id']].items():
            if criterion not in ('abertura', 'encerramento'):
                assert value['estado'] != 'ausente', (row['dialogue_id'], criterion)


def test_cited_turns_belong_to_the_student_when_credited(generated):
    rows, references = generated
    for row in rows:
        speakers = {turn['id']: turn['speaker'] for turn in row['turns']}
        for value in references[row['dialogue_id']].values():
            if value['estado'] in ('abordado', 'parcial'):
                assert any(speakers[ref] == 'student' for ref in value['falas'])


def test_write_refuses_to_overwrite(tmp_path, generated):
    rows, references = generated
    output = tmp_path / 'conjunto'
    cases.write(output, rows, references)
    stats = json.loads((output / 'estatisticas.json').read_text(encoding='utf-8'))
    assert stats['falas_estudante_compartilhadas'] == {'treino∩validacao': 0, 'treino∩teste': 0,
                                                       'validacao∩teste': 0}
    assert len(list((output / 'referencias-assistidas').glob('*.json'))) == 240
    with pytest.raises(FileExistsError):
        cases.write(output, rows, references)
