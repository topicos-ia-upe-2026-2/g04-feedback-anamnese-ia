"""Serviço do avaliador para a API: casos, perfil e devolutiva, sem carregar MLX."""
import copy
import json
from pathlib import Path

import pytest

from motor import anamnese, feedback_service
from motor.data import sha256
from motor.feedback import ContextBudgetError

ROOT = Path(__file__).resolve().parents[1]
ROTEIRO = json.loads((ROOT / 'examples/roteiro_respiratorio.json').read_text())
RUBRICA = json.loads((ROOT / 'configs/rubrica_feedback_respiratorio_v1.json').read_text())


def classify_example():
    dialogue = json.loads((ROOT / 'examples/anamnese_revisada.json').read_text())

    def label(text, speaker, history):
        return 'pergunta' if speaker == 'student' and text.endswith('?') else 'outra_fala'

    label.unit = 'segment'

    def extract(text, history):
        if text == 'Quando a tosse começou?':
            return [{'slot': 'symptom', 'value': 'cough', 'attributes': ['when check']}]
        if 'medicamento' in text:
            return [{'slot': 'medication', 'value': 'medication', 'attributes': []}]
        return []

    # Round-trip as the HTTP client would send it.
    return json.loads(json.dumps(anamnese.classify_dialogue(dialogue, label, extract, ROTEIRO)))


@pytest.fixture
def classificacao():
    return classify_example()


def decisions(messages):
    payload = json.loads(messages[-1]['content'])
    rows = {item['id']: {'decisao': 'ausente', 'falas': [], 'justificativa': 'Não observado.'}
            for item in payload['criterios']}
    rows['hda_duracao'] = {'decisao': 'adequado', 'falas': ['5'], 'justificativa': 'Perguntou a duração.'}
    return json.dumps(rows)


def service(generate=decisions, profile=None):
    return feedback_service.FeedbackService(
        generate, feedback_service.load_cases(),
        profile or feedback_service.load_evaluator_profile(feedback_service.BASE_PROFILE))


# T1 · registro de casos e resolução de roteiro/rubrica

def test_registry_resolves_case_by_roteiro_id(classificacao):
    roteiro, rubrica, origem = feedback_service.resolve_case(classificacao, feedback_service.load_cases())
    assert (roteiro, rubrica, origem) == (ROTEIRO, RUBRICA, 'registro')


def test_inline_roteiro_and_rubrica_take_precedence(classificacao):
    rubrica = copy.deepcopy(RUBRICA)
    rubrica['id'] = 'rubrica-enviada'
    resolved = feedback_service.resolve_case(classificacao, {}, roteiro=ROTEIRO, rubrica=rubrica)
    assert resolved == (ROTEIRO, rubrica, 'requisicao')


@pytest.mark.parametrize('inline', [{'roteiro': ROTEIRO}, {'rubrica': RUBRICA}])
def test_inline_requires_both_documents(classificacao, inline):
    with pytest.raises(ValueError, match='juntos'):
        feedback_service.resolve_case(classificacao, feedback_service.load_cases(), **inline)


def test_inline_roteiro_must_match_the_classification(classificacao):
    roteiro = dict(ROTEIRO, id='outro-caso')
    rubrica = dict(RUBRICA, roteiro_id='outro-caso')
    with pytest.raises(ValueError, match='roteiro'):
        feedback_service.resolve_case(classificacao, {}, roteiro=roteiro, rubrica=rubrica)


def test_inline_rubrica_must_fit_the_roteiro(classificacao):
    rubrica = copy.deepcopy(RUBRICA)
    rubrica['criterios'][0]['item_roteiro'] = 'item_inexistente'
    with pytest.raises(ValueError):
        feedback_service.resolve_case(classificacao, {}, roteiro=ROTEIRO, rubrica=rubrica)


def test_unknown_roteiro_without_inline_documents(classificacao):
    with pytest.raises(ValueError, match='registro'):
        feedback_service.resolve_case(classificacao, {})


def test_registry_rejects_case_key_that_differs_from_roteiro(tmp_path):
    path = tmp_path / 'casos.json'
    path.write_text(json.dumps({'versao': 1, 'casos': {'outro': {
        'roteiro': 'examples/roteiro_respiratorio.json',
        'rubrica': 'configs/rubrica_feedback_respiratorio_v1.json'}}}))
    with pytest.raises(ValueError):
        feedback_service.load_cases(path)


# T2 · perfil do avaliador

def write_profile(tmp_path, **changes):
    profile = {'versao': 1, 'id': 'teste', 'modo_padrao': 'hibrido', 'adaptador': None,
               'adaptador_sha256': None, 'registro_teste': None, **changes}
    path = tmp_path / 'perfil.json'
    path.write_text(json.dumps(profile))
    return path


def fake_adapter(tmp_path):
    adapter = tmp_path / 'selecionado'
    adapter.mkdir()
    (adapter / 'adapter_config.json').write_text('{}')
    (adapter / 'adapters.safetensors').write_bytes(b'pesos')
    record = tmp_path / 'registro.json'
    record.write_text('{}')
    hashes = {name: sha256(adapter / name) for name in ('adapter_config.json', 'adapters.safetensors')}
    return adapter, record, hashes


def test_base_profile_uses_the_base_model():
    profile = feedback_service.load_evaluator_profile(feedback_service.BASE_PROFILE)
    assert profile['id'] == 'base'
    assert profile['adaptador_path'] is None
    assert profile['modo_padrao'] == 'hibrido'


def test_profile_with_verified_adapter(tmp_path):
    adapter, record, hashes = fake_adapter(tmp_path)
    path = write_profile(tmp_path, adaptador='selecionado', adaptador_sha256=hashes, registro_teste='registro.json')
    profile = feedback_service.load_evaluator_profile(path, root=tmp_path)
    assert profile['adaptador_path'] == adapter
    assert profile['registro_teste_sha256'] == sha256(record)


def test_profile_refuses_adapter_with_other_hash(tmp_path):
    _, _, hashes = fake_adapter(tmp_path)
    hashes['adapters.safetensors'] = '0' * 64
    path = write_profile(tmp_path, adaptador='selecionado', adaptador_sha256=hashes, registro_teste='registro.json')
    with pytest.raises(ValueError, match='hash'):
        feedback_service.load_evaluator_profile(path, root=tmp_path)


@pytest.mark.parametrize('changes', [
    {'versao': 2},
    {'modo_padrao': 'livre'},
    {'adaptador': '/caminho/absoluto', 'adaptador_sha256': {}, 'registro_teste': 'registro.json'},
    {'adaptador_sha256': {'adapters.safetensors': 'x'}},
    {'extra': True},
])
def test_profile_rejects_invalid_fields(tmp_path, changes):
    fake_adapter(tmp_path)
    with pytest.raises(ValueError):
        feedback_service.load_evaluator_profile(write_profile(tmp_path, **changes), root=tmp_path)


# T3 · serviço de avaliação

def test_run_returns_formative_feedback_with_provenance(classificacao):
    calls = []

    def generate(messages):
        calls.append(messages)
        return decisions(messages)

    result = service(generate).run(classificacao)

    assert result['status'].startswith('preliminar')
    assert result['avaliacao']['hda_duracao']['estado'] == 'abordado'
    assert 'feedback_formativo' in result
    assert len(calls) == 2  # leitura híbrida e conferência da transcrição
    origin = result['proveniencia']
    assert origin['origem_rubrica'] == 'registro'
    assert origin['perfil_avaliador'] == 'base'
    assert origin['adaptador_sha256'] is None
    assert origin['avaliador_sha256'] == sha256(ROOT / 'motor/feedback.py')
    assert origin['insumos_sha256']['classificacao'] == feedback_service.canonical_sha256(classificacao)


def test_invalid_generation_is_reported_without_repair(classificacao):
    result = service(lambda _: '```json\n{}\n```').run(classificacao)
    assert result['status'] == 'revisao_necessaria'
    assert result['motivo'] == 'saida_avaliador_invalida'
    assert 'feedback_formativo' not in result


def test_context_budget_is_reported(classificacao):
    def too_long(messages):
        raise ContextBudgetError()

    result = service(too_long).run(classificacao)
    assert (result['status'], result['motivo']) == ('revisao_necessaria', 'contexto_excedido')


def test_rules_mode_does_not_call_the_model(classificacao):
    def forbidden(messages):
        pytest.fail('O modo regras chamou o modelo')

    result = service(forbidden).run(classificacao, modo='regras')
    assert result['status'] == 'cobertura'
    assert 'modelo' not in result['proveniencia']


def test_incomplete_transcript_and_inline_rubric_reach_the_evaluator(classificacao):
    seen = []

    def generate(messages):
        seen.append(json.loads(messages[-1]['content'])['transcricao_completa'])
        return decisions(messages)

    result = service(generate).run(classificacao, roteiro=ROTEIRO, rubrica=RUBRICA, completa=False)
    assert result['proveniencia']['origem_rubrica'] == 'requisicao'
    assert seen and not any(seen)


def test_inconsistent_classification_is_rejected_before_generation(classificacao):
    classificacao['resumo_roteiro'][0]['evidencias'] = ['99']

    def forbidden(messages):
        pytest.fail('Entrada inválida chegou ao modelo')

    with pytest.raises(ValueError):
        service(forbidden).run(classificacao)
