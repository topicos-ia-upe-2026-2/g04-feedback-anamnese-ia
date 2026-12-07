"""HTTP contract tests that run without loading MLX weights."""
from importlib import import_module
from threading import get_ident

import pytest

from motor import feedback_service
from motor.feedback import ContextBudgetError
from motor.model import ModelOutputError
from tests.test_feedback_service import ROTEIRO, RUBRICA, classify_example, decisions


@pytest.fixture
def client_for(monkeypatch):
    pytest.importorskip('fastapi')
    pytest.importorskip('httpx2')
    client_class = import_module('fastapi.testclient').TestClient
    api = import_module('motor.api')

    def client(extractor=None, load=None, feedback=None):
        monkeypatch.setattr(api, 'get_extractor', load or (lambda _: extractor))
        monkeypatch.setattr(api, 'load_feedback_service', feedback or (lambda: None))
        return client_class(api.app)

    return client


def test_extract_passes_history_to_one_loaded_lora04_extractor(client_for):
    history = [{'speaker': 'patient', 'text': 'I have a cough.'}]
    acts = [{'slot': 'symptom', 'value': 'cough', 'attributes': ['since when check']}]
    adapters = []
    load_threads = []

    def extract(text, prior):
        assert get_ident() == load_threads[0]
        assert (text, prior) == ('When did it start?', history)
        return acts

    def load(adapter):
        adapters.append(adapter)
        load_threads.append(get_ident())
        return extract

    with client_for(extract, load=load) as client:
        for _ in range(2):
            response = client.post('/extract', json={'text': 'When did it start?', 'history': history})
            assert response.status_code == 200
            assert response.json() == {'acts': acts}

    assert len(adapters) == 1
    assert str(adapters[0]).endswith('/artifacts/lora04/melhor')


@pytest.mark.parametrize('payload', [
    {'text': '   '},
    {'text': 'Hello', 'history': [{'speaker': 'unknown', 'text': 'Hi'}]},
])
def test_extract_rejects_invalid_input_before_inference(client_for, payload):
    def extract(*args):
        pytest.fail('Invalid input reached inference')

    with client_for(extract) as client:
        assert client.post('/extract', json=payload).status_code == 422


def test_extract_reports_invalid_model_output_as_an_error(client_for):
    def extract(text, history):
        assert history == []
        raise ModelOutputError('invalid JSON', 'json_cmas_invalido')

    with client_for(extract) as client:
        response = client.post('/extract', json={'text': 'Hello'})

    assert response.status_code == 500
    assert response.json() == {'detail': {'code': 'json_cmas_invalido'}}


def evaluator(generate=decisions, threads=None):
    def load():
        if threads is not None:
            threads.append(get_ident())
        profile = feedback_service.load_evaluator_profile(feedback_service.BASE_PROFILE)
        return feedback_service.FeedbackService(generate, feedback_service.load_cases(), profile)
    return load


def test_feedback_returns_the_evaluator_output_from_one_loaded_service(client_for):
    threads, calls = [], []

    def generate(messages):
        assert get_ident() == threads[0]
        calls.append(messages)
        return decisions(messages)

    with client_for(feedback=evaluator(generate, threads)) as client:
        for _ in range(2):
            response = client.post('/feedback', json={'classificacao': classify_example()})
            assert response.status_code == 200
            body = response.json()
            assert body['status'].startswith('preliminar')
            assert body['avaliacao']['hda_duracao']['estado'] == 'abordado'
            assert {'pontos_fortes', 'acoes_de_melhoria'} <= body['feedback_formativo'].keys()
            assert body['proveniencia']['origem_rubrica'] == 'registro'

    assert len(threads) == 1
    assert len(calls) == 4


def test_feedback_accepts_inline_roteiro_and_rubrica(client_for):
    payload = {'classificacao': classify_example(), 'roteiro': ROTEIRO, 'rubrica': RUBRICA}
    with client_for(feedback=evaluator()) as client:
        response = client.post('/feedback', json=payload)
    assert response.status_code == 200
    assert response.json()['proveniencia']['origem_rubrica'] == 'requisicao'


def test_feedback_rules_mode_skips_the_model(client_for):
    def forbidden(messages):
        pytest.fail('O modo regras chamou o modelo')

    with client_for(feedback=evaluator(forbidden)) as client:
        response = client.post('/feedback', json={'classificacao': classify_example(), 'modo': 'regras'})
    assert response.status_code == 200
    assert response.json()['status'] == 'cobertura'


def broken_summary():
    classificacao = classify_example()
    classificacao['resumo_roteiro'][0]['evidencias'] = ['99']
    return classificacao


def unknown_case():
    classificacao = classify_example()
    classificacao['roteiro_id'] = 'caso-sem-registro'
    return classificacao


@pytest.mark.parametrize('payload', [
    lambda: {'classificacao': classify_example(), 'rubrica': RUBRICA},
    lambda: {'classificacao': classify_example(), 'roteiro': ROTEIRO},
    lambda: {'classificacao': broken_summary()},
    lambda: {'classificacao': unknown_case()},
    lambda: {'classificacao': classify_example(), 'modo': 'livre'},
    lambda: {'classificacao': {}},
    dict,
])
def test_feedback_rejects_invalid_input_before_generation(client_for, payload):
    def forbidden(messages):
        pytest.fail('Entrada inválida chegou ao avaliador')

    with client_for(feedback=evaluator(forbidden)) as client:
        assert client.post('/feedback', json=payload()).status_code == 422


@pytest.mark.parametrize('generate, code', [
    (lambda _: 'Aqui está: {}', 'saida_avaliador_invalida'),
    (lambda _: (_ for _ in ()).throw(ContextBudgetError()), 'contexto_excedido'),
    (lambda _: (_ for _ in ()).throw(RuntimeError('Metal indisponível')), 'falha_avaliador'),
])
def test_feedback_reports_evaluator_failure_as_500(client_for, generate, code):
    with client_for(feedback=evaluator(generate)) as client:
        response = client.post('/feedback', json={'classificacao': classify_example()})

    assert response.status_code == 500
    detail = response.json()['detail']
    assert detail['code'] == code
    assert {row['id'] for row in detail['resumo_roteiro']} == {item['id'] for item in ROTEIRO['itens']}
    assert 'latencia_s' in detail


def test_endpoints_can_be_disabled_to_load_a_single_model(client_for, monkeypatch):
    monkeypatch.setenv('API_ENDPOINTS', 'feedback')

    def no_extractor(adapter):
        pytest.fail('O extrator foi carregado com /extract desativado')

    with client_for(load=no_extractor, feedback=evaluator()) as client:
        response = client.post('/extract', json={'text': 'Hello'})
        assert response.status_code == 503
        assert response.json() == {'detail': {'code': 'endpoint_desativado'}}
        assert client.post('/feedback', json={'classificacao': classify_example()}).status_code == 200


@pytest.mark.parametrize('value', ['', 'extract,outro'])
def test_rejects_unknown_endpoint_configuration(client_for, monkeypatch, value):
    monkeypatch.setenv('API_ENDPOINTS', value)
    with pytest.raises(ValueError, match='API_ENDPOINTS'), client_for(feedback=evaluator()):
        pass
