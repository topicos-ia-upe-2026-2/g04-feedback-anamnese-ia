import json
from hashlib import sha256

import pytest


def test_prepare_and_check_reconciliation(tmp_path, monkeypatch):
    from motor import pilot_review

    monkeypatch.setattr(pilot_review, 'MIN_DIALOGUES', 1)
    monkeypatch.setattr(pilot_review, 'MIN_QUESTIONS', 1)
    source = tmp_path / 'pack.json'
    first = tmp_path / 'a.json'
    second = tmp_path / 'b.json'
    reconciled = tmp_path / 'c.json'
    turn = {'id': '1', 'source_role': 'student', 'text': 'Usou dipirona?'}
    row = {'dialogue_id': 'ficticio', 'contrast_group': 'ficticio', 'turns': [turn]}
    source.write_text(json.dumps([row]), encoding='utf-8')
    for path, name, value in ((first, 'A', 'dipyrone'), (second, 'B', 'metamizole')):
        span = {'inicio': 0, 'fim': len(turn['text']), 'tipo': 'pergunta',
                'acts': [{'slot': 'medication', 'value': value, 'attributes': []}]}
        path.write_text(json.dumps({
            'reviewer_id': name, 'human': True, 'blind': True,
            'source_sha256': sha256(source.read_bytes()).hexdigest(),
            'dialogues': [dict(row, turns=[dict(turn, speaker='student', trechos=[span])])],
        }), encoding='utf-8')
    originals = first.read_bytes(), second.read_bytes()

    pilot_review.main(['preparar', '--packet', str(source), '--first', str(first),
                       '--second', str(second), '--output', str(reconciled)])
    draft = json.loads(reconciled.read_text(encoding='utf-8'))
    assert draft['human'] is draft['blind'] is False
    assert draft['resolutions'] == {'ficticio/1': ''}
    assert draft['dialogues'] == json.loads(originals[0])['dialogues']
    command = ['conferir', '--packet', str(source), '--first', str(first),
               '--second', str(second), '--reconciled', str(reconciled)]
    with pytest.raises(SystemExit):
        pilot_review.main(command)
    draft.update(human=True, reviewer_id='C')
    reconciled.write_text(json.dumps(draft), encoding='utf-8')
    with pytest.raises(SystemExit):
        pilot_review.main(command)
    draft['resolutions']['ficticio/1'] = 'Mantido o termo inglês dipyrone.'
    reconciled.write_text(json.dumps(draft), encoding='utf-8')
    pilot_review.main(command)
    assert (first.read_bytes(), second.read_bytes()) == originals
