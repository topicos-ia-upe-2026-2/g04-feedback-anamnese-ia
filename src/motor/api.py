"""Local HTTP interface for the LoRA-04 CMAS extractor and the formative evaluator."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from motor.feedback_service import load_feedback_service
from motor.model import ModelOutputError, get_extractor

ADAPTER_PATH = Path(__file__).resolve().parents[1] / 'artifacts/lora04/melhor'
ENDPOINTS = ('extract', 'feedback')


def enabled_endpoints():
    # Each endpoint holds its own copy of the base model; load only what this server will serve.
    value = os.environ.get('API_ENDPOINTS', ','.join(ENDPOINTS))
    names = {name.strip() for name in value.split(',') if name.strip()}
    if not names or not names <= set(ENDPOINTS):
        raise ValueError(f'API_ENDPOINTS aceita {", ".join(ENDPOINTS)}: {value!r}')
    return names


def service(request, name):
    loaded = getattr(request.app.state, name)
    if loaded is None:
        raise HTTPException(status_code=503, detail={'code': 'endpoint_desativado'})
    return loaded


class HistoryTurn(BaseModel):
    speaker: Literal['doctor', 'student', 'patient']
    text: str


class ExtractInput(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    history: list[HistoryTurn] = Field(default_factory=list)


class Act(BaseModel):
    slot: str
    value: str
    attributes: list[str]


class ExtractOutput(BaseModel):
    acts: list[Act]


class FeedbackInput(BaseModel):
    """Saída de `motor.anamnese`; roteiro e rubrica opcionais, sempre em par."""
    classificacao: dict[str, Any]
    roteiro: dict[str, Any] | None = None
    rubrica: dict[str, Any] | None = None
    transcricao_completa: bool = True
    modo: Literal['regras', 'texto', 'hibrido'] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    names = enabled_endpoints()
    app.state.extractor = get_extractor(str(ADAPTER_PATH)) if 'extract' in names else None
    app.state.feedback = load_feedback_service() if 'feedback' in names else None
    yield


app = FastAPI(title='Extração CMAS e feedback de anamnese local', lifespan=lifespan)


@app.post('/extract', response_model=ExtractOutput)
async def extract(payload: ExtractInput, request: Request):
    # MLX needs inference to run on the same thread that loaded the weights.
    history = [turn.model_dump() for turn in payload.history]
    try:
        acts = service(request, 'extractor')(payload.text, history)
    except ModelOutputError as exc:
        raise HTTPException(status_code=500, detail={'code': exc.code}) from exc
    return {'acts': acts}


@app.post('/feedback')
async def feedback(payload: FeedbackInput, request: Request):
    # Same thread rule as /extract: the evaluator weights were loaded in the lifespan.
    evaluator = service(request, 'feedback')
    try:
        result = evaluator.run(
            payload.classificacao, roteiro=payload.roteiro, rubrica=payload.rubrica,
            completa=payload.transcricao_completa, modo=payload.modo,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={'code': 'entrada_invalida', 'mensagem': str(exc)}) from exc
    if result['status'] == 'revisao_necessaria':
        raise HTTPException(status_code=500, detail={
            'code': result['motivo'], 'resumo_roteiro': result['resumo_roteiro'],
            'latencia_s': result['latencia_s'],
        })
    return result
