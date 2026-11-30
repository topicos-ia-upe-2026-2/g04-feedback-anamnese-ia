"""HTTP contract tests that run without loading MLX weights."""
from importlib import import_module
from threading import get_ident

import pytest

from motor.model import ModelOutputError


@pytest.fixture
def client_for(monkeypatch):
    pytest.importorskip('fastapi')
    pytest.importorskip('httpx2')
    client_class = import_module('fastapi.testclient').TestClient
    api = import_module('motor.api')

    def client(extractor, load=None):
        monkeypatch.setattr(api, 'get_extractor', load or (lambda _: extractor))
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
