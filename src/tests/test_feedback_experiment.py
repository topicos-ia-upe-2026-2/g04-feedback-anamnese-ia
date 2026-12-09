import json

import pytest

from motor import feedback
from motor import feedback_experiment as experiment


def test_rejects_variants_from_same_case_across_partitions():
    rows = [
        {'dialogue_id': 'a', 'familia': 'caso-x', 'particao': 'treino'},
        {'dialogue_id': 'b', 'familia': 'caso-x', 'particao': 'teste'},
    ]
    with pytest.raises(ValueError, match='família'):
        experiment.verify_groups(rows)


def test_rejects_double_use_of_a_dialogue():
    rows = [
        {'dialogue_id': 'a', 'familia': 'caso-x', 'particao': 'treino'},
        {'dialogue_id': 'a', 'familia': 'caso-y', 'particao': 'treino'},
    ]
    with pytest.raises(ValueError, match='repetido'):
        experiment.verify_groups(rows)


def test_score_counts_failed_outputs_as_missed_critical_cases_and_reports_qwk():
    criteria = [{'id': 'a', 'dimensao': 'profundidade_hda', 'prioridade': 'critica'}]
    rows = [
        ({'a': {'nivel': 0, 'estado': 'ausente'}},
         {'status': 'preliminar', 'avaliacao': {'a': {'nivel': 0, 'estado': 'ausente'}}}),
        ({'a': {'nivel': 3, 'estado': 'abordado'}},
         {'status': 'preliminar', 'avaliacao': {'a': {'nivel': 3, 'estado': 'abordado'}}}),
        ({'a': {'nivel': 0, 'estado': 'ausente'}},
         {'status': 'revisao_necessaria', 'avaliacao': {}}),
    ]
    score = experiment.score(rows, criteria)
    assert score['omissoes_criticas_referencia'] == 2
    assert score['omissoes_criticas_detectadas'] == 1
    assert score['recall_criticas'] == 0.5
    assert score['falhas'] == 1
    assert score['dimensoes']['profundidade_hda'] == {'qwk': 1.0, 'mae': 0.0, 'pares': 2, 'referencias': 3}


def test_supervised_target_reuses_reviewed_scores_and_feedback_prompt():
    pack = {'falas': [], 'criterios': [], 'itens_roteiro': [], 'transcricao_completa': True,
            'resumo_roteiro': []}
    target = {'hda': {'estado': 'abordado', 'nivel': 2, 'falas': ['1'], 'justificativa': 'Observado.'}}
    messages = experiment.supervised(pack, target)['messages']
    assert feedback.decode_decisions(messages[-1]['content']) == target
    assert messages[-1]['role'] == 'assistant'
    assert json.loads(messages[1]['content'])['resumo_roteiro'] == []


def test_freeze_rejects_transcript_duplicates_even_if_ids_are_renamed(tmp_path):
    (tmp_path / 'rubrica').write_text('{}')
    (tmp_path / 'perfil').write_text('{}')
    (tmp_path / 'roteiro').write_text('{}')
    (tmp_path / 'referencia').write_text('{}')
    rows = []
    for dialogue, partition, text in [('a', 'treino', 'Em que dia?'), ('b', 'teste', 'Em que dia.')]:
        (tmp_path / dialogue).write_text(json.dumps({'turns': [{'speaker': 'student', 'text': text}]}))
        rows.append({
            'dialogue_id': dialogue, 'familia': dialogue, 'particao': partition, 'roteiro': 'roteiro',
            'rubrica': 'rubrica', 'referencia': 'referencia', 'classificacoes': {'700': dialogue},
        })
    manifest = tmp_path / 'manifesto.json'
    manifest.write_text(json.dumps({'dialogos': rows, 'perfis_cmas': {'700': 'perfil'}}))
    with pytest.raises(ValueError, match='Transcrição repetida'):
        experiment.frozen_inputs(manifest)


def test_registration_pins_profile_and_adapter_hash(tmp_path):
    manifest = tmp_path / 'manifesto.json'
    manifest.write_text('{}')
    (tmp_path / 'adapter_config.json').write_text('{}')
    weights = tmp_path / 'adapters.safetensors'
    weights.write_bytes(b'checkpoint-a')
    original = experiment.registration_for(manifest, {}, '700', tmp_path)
    assert original != experiment.registration_for(manifest, {}, 'r5', tmp_path)
    weights.write_bytes(b'checkpoint-b')
    assert original != experiment.registration_for(manifest, {}, '700', tmp_path)
