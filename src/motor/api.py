"""Local HTTP interface for the LoRA-04 CMAS extractor."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints

from motor.model import ModelOutputError, get_extractor

ADAPTER_PATH = Path(__file__).resolve().parents[1] / 'artifacts/lora04/melhor'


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


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.extractor = get_extractor(str(ADAPTER_PATH))
    yield


app = FastAPI(title='Extração CMAS local', lifespan=lifespan)


@app.post('/extract', response_model=ExtractOutput)
async def extract(payload: ExtractInput, request: Request):
    # MLX needs inference to run on the same thread that loaded the weights.
    history = [turn.model_dump() for turn in payload.history]
    try:
        acts = request.app.state.extractor(payload.text, history)
    except ModelOutputError as exc:
        raise HTTPException(status_code=500, detail={'code': exc.code}) from exc
    return {'acts': acts}
