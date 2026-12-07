import pytest

from motor import feedback_experiment, feedback_review


def test_development_preflight_does_not_open_test_reference(tmp_path):
    import json

    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data))
        return name

    rows = []
    for part in ('treino', 'validacao', 'teste'):
        source = save(part, {'turns': [{'speaker': 'student', 'text': part}]})
        reference = f'{part}.review.json'
        if part != 'teste':
            save(reference, {})
        rows.append({'dialogue_id': part, 'familia': part, 'particao': part,
                     'classificacoes': {'700': source}, 'roteiro': 'roteiro', 'referencia': reference})
    save('rubrica', {})
    save('roteiro', {})
    save('perfil', {})
    manifest = tmp_path / save('manifest', {'rubrica': 'rubrica', 'perfis_cmas': {'700': 'perfil'}, 'dialogos': rows})
    _, hashes = feedback_experiment.frozen_inputs(manifest, references={'treino', 'validacao'})
    assert 'teste.review.json' not in hashes
    with pytest.raises(FileNotFoundError):
        feedback_experiment.frozen_inputs(manifest)


def test_pack_has_no_machine_outputs_or_family_labels():
    case = {'dialogue_id': 'AN001', 'familia': 'F01', 'particao': 'teste', 'classificacoes': {'700': 'privado'},
            'turns': [{'id': 'F01', 'speaker': 'student', 'text': 'Qual é o motivo da consulta?'}]}
    packet = feedback_review.public_packet([case], 'teste', {'criterios': []}, {'itens': []})
    assert packet['dialogos'] == [
        {'dialogue_id': 'AN001', 'turns': case['turns'], 'transcricao_completa': True},
    ]


def test_conciliation_requires_distinct_preceptors_and_note_for_divergence():
    first = {'revisor': 'A', 'avaliacoes': {'AN001': {'item': {'estado': 'ausente'}}}}
    second = {'revisor': 'B', 'avaliacoes': {'AN001': {'item': {'estado': 'parcial'}}}}
    final = {'avaliacoes': second['avaliacoes'], 'resolucoes': {}}
    with pytest.raises(ValueError, match='divergência'):
        feedback_review.reconciled(first, second, final)
    final['resolucoes']['AN001/item'] = 'O segmento foi iniciado.'
    assert feedback_review.reconciled(first, second, final)['AN001']['revisores'] == ['A', 'B']
    with pytest.raises(ValueError, match='distintos'):
        feedback_review.reconciled(first, dict(second, revisor=' a '), final)
