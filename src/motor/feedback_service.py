"""Avaliador formativo para a API: classificação pronta → devolutiva.

Compõe `motor.feedback` sem alterá-lo, para preservar o hash registrado nas rodadas do avaliador.
"""
import hashlib
import json
import logging
import os
from pathlib import Path

from motor import feedback
from motor.anamnese import rubric_index, unique_object
from motor.data import sha256
from motor.feedback import (
    CONTEXT_BUDGET,
    MAX_OUTPUT_TOKENS,
    MODOS,
    ContextBudgetError,
    build_pack,
    evaluate,
    validate_rubrica,
)
from motor.model import MODEL_ID, MODEL_REVISION, TEMPLATE_SHA256

SRC = Path(__file__).resolve().parents[1]
CASES_PATH = SRC / 'configs/feedback_casos.json'
BASE_PROFILE = SRC / 'configs/feedback_avaliador_base.json'
LOGGER = logging.getLogger(__name__)
ADAPTER_FILES = ('adapter_config.json', 'adapters.safetensors')
PROFILE_FIELDS = {'versao', 'id', 'modo_padrao', 'adaptador', 'adaptador_sha256', 'registro_teste'}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_object)


def canonical_sha256(value):
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def relative_path(value, root, field):
    if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
        raise ValueError(f'{field} precisa ser um caminho relativo a src/')
    return root / value


def check_case(roteiro, rubrica):
    rubric_index(roteiro)
    validate_rubrica(rubrica, roteiro)


def load_cases(path=CASES_PATH, *, root=SRC):
    """Registro versionado roteiro_id → roteiro e rubrica revisados pelo projeto."""
    data = read_json(path)
    if not isinstance(data, dict) or data.get('versao') != 1 or not isinstance(data.get('casos'), dict):
        raise ValueError('Versão ou formato do registro de casos inválido')
    cases = {}
    for key, entry in data['casos'].items():
        if not isinstance(entry, dict) or set(entry) != {'roteiro', 'rubrica'}:
            raise ValueError(f'Caso inválido no registro: {key}')
        roteiro = read_json(relative_path(entry['roteiro'], root, 'roteiro'))
        rubrica = read_json(relative_path(entry['rubrica'], root, 'rubrica'))
        if roteiro.get('id') != key:
            raise ValueError(f'O caso {key} aponta para o roteiro {roteiro.get("id")}')
        check_case(roteiro, rubrica)
        cases[key] = {'roteiro': roteiro, 'rubrica': rubrica}
    return cases


def resolve_case(classificacao, cases, *, roteiro=None, rubrica=None):
    """Usa roteiro e rubrica enviados juntos na requisição; sem eles, o registro pelo roteiro_id."""
    if (roteiro is None) != (rubrica is None):
        raise ValueError('Envie roteiro e rubrica juntos ou omita os dois')
    roteiro_id = classificacao['roteiro_id']
    if roteiro is not None:
        if roteiro.get('id') != roteiro_id:
            raise ValueError('O roteiro enviado não corresponde ao roteiro_id da classificação')
        check_case(roteiro, rubrica)
        return roteiro, rubrica, 'requisicao'
    case = cases.get(roteiro_id)
    if case is None:
        raise ValueError(f'Roteiro sem registro no servidor: {roteiro_id}')
    return case['roteiro'], case['rubrica'], 'registro'


def load_evaluator_profile(path, *, root=SRC):
    """Perfil do avaliador: modelo base ou adaptador conferido por hash antes da carga."""
    data = read_json(path)
    if not isinstance(data, dict) or set(data) != PROFILE_FIELDS or data['versao'] != 1:
        raise ValueError('Versão ou campos do perfil do avaliador inválidos')
    if not isinstance(data['id'], str) or not data['id'].strip():
        raise ValueError('O perfil do avaliador precisa de id')
    if data['modo_padrao'] not in MODOS:
        raise ValueError(f'Modo padrão inválido: {data["modo_padrao"]}')
    profile = {**data, 'perfil_sha256': sha256(path), 'adaptador_path': None, 'registro_teste_sha256': None}
    if data['adaptador'] is None:
        if data['adaptador_sha256'] is not None or data['registro_teste'] is not None:
            raise ValueError('Hashes e registro de teste exigem um adaptador')
        return profile
    adapter = relative_path(data['adaptador'], root, 'adaptador')
    expected = data['adaptador_sha256']
    if not isinstance(expected, dict) or set(expected) != set(ADAPTER_FILES):
        raise ValueError(f'adaptador_sha256 precisa registrar {", ".join(ADAPTER_FILES)}')
    observed = {name: sha256(adapter / name) for name in ADAPTER_FILES}
    if observed != expected:
        raise ValueError('O hash do adaptador não corresponde ao perfil do avaliador')
    record = relative_path(data['registro_teste'], root, 'registro_teste')
    profile.update(adaptador_path=adapter, registro_teste_sha256=sha256(record))
    return profile


def mlx_generator(profile):
    """Carrega o avaliador já na criação, na thread que fará a inferência."""
    from motor.model import MLXExtractor

    adapter = profile['adaptador_path']
    backend = MLXExtractor(adapter_path=str(adapter) if adapter else None, max_tokens=MAX_OUTPUT_TOKENS)

    def generate(messages):
        tokens = backend.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if len(tokens) + MAX_OUTPUT_TOKENS > CONTEXT_BUDGET:
            raise ContextBudgetError()
        try:
            return backend.generate_messages(messages)
        except Exception:
            # evaluate() turns this into `falha_avaliador`; keep the cause in the server log.
            LOGGER.exception('Falha na geração do avaliador')
            raise

    return generate


class FeedbackService:
    def __init__(self, generate, cases, profile):
        self.generate = generate
        self.cases = cases
        self.profile = profile

    def run(self, classificacao, *, roteiro=None, rubrica=None, completa=True, modo=None):
        """Valida a entrada (ValueError/KeyError/TypeError) e devolve o resultado de `evaluate`."""
        modo = modo or self.profile['modo_padrao']
        if modo not in MODOS:
            raise ValueError(f'Modo inválido: {modo}')
        roteiro, rubrica, origem = resolve_case(classificacao, self.cases, roteiro=roteiro, rubrica=rubrica)
        pack = build_pack(classificacao, roteiro, rubrica, completa=completa)
        result = evaluate(pack, self.generate, verify=self.generate, modo=modo)
        result['proveniencia'] = self.provenance(classificacao, roteiro, rubrica, origem, modo)
        return result

    def provenance(self, classificacao, roteiro, rubrica, origem, modo):
        profile = self.profile
        result = {
            'insumos_sha256': {name: canonical_sha256(value) for name, value in
                               (('classificacao', classificacao), ('roteiro', roteiro), ('rubrica', rubrica))},
            'origem_rubrica': origem,
            'avaliador_sha256': sha256(feedback.__file__),
            'servico_sha256': sha256(__file__),
            'perfil_avaliador': profile['id'],
            'perfil_avaliador_sha256': profile['perfil_sha256'],
            'adaptador_sha256': profile['adaptador_sha256'],
            'registro_teste_sha256': profile['registro_teste_sha256'],
        }
        if modo != 'regras':
            result.update(modelo=MODEL_ID, revisao=MODEL_REVISION, template_sha256=TEMPLATE_SHA256)
        return result


def profile_path():
    value = os.environ.get('FEEDBACK_PROFILE')
    if not value:
        return BASE_PROFILE
    path = Path(value)
    return path if path.is_absolute() else SRC / path


def load_feedback_service():
    profile = load_evaluator_profile(profile_path())
    return FeedbackService(mlx_generator(profile), load_cases(), profile)
