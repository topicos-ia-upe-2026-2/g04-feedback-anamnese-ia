import importlib
from pathlib import Path

import pytest


def api():
    try:
        return importlib.import_module('motor.turn_type')
    except ModuleNotFoundError as exc:
        if exc.name != 'motor.turn_type':
            raise
        pytest.fail('Turn type training and evaluation are unavailable')


def test_context_contains_only_previous_two_turns():
    module = api()
    path = Path(__file__).resolve().parents[1] / 'examples/anamneses_pt/test.jsonl'
    dialogues = module.read_dialogues(path)
    first = dialogues[0]
    examples = list(module.iter_examples([first]))
    history = [
        {'speaker': turn['speaker'], 'text': turn['text']}
        for turn in first['turns'][1:3]
    ]
    assert examples[3]['history'] == history
    assert len(examples) == len(first['turns'])


def test_macro_f1_counts_unclassified_turns_as_false_negatives():
    module = api()
    scores = module.score_turn_types(list(module.TURN_TYPES), ['pergunta', None, 'outra_fala', 'outra_fala'])
    assert scores['coverage'] == 0.75
    assert scores['macro_f1'] == pytest.approx((1 + 0 + 0 + 2 / 3) / 4)
    assert scores['confusion']['resposta']['inconclusivo'] == 1


def test_rules_handle_indirect_question_patient_question_and_short_answer():
    rules = api().rules_baseline
    assert rules('Me conta como começou a falta de ar.', 'student', []) == 'pergunta'
    assert rules('Isso pode ter a ver com o serviço?', 'patient', []) == 'pergunta'
    history = [{'speaker': 'student', 'text': 'Alguém fuma em casa?'}]
    assert rules('Sim.', 'patient', history) == 'resposta'
    assert rules('Antes de começar, eu trouxe os exames.', 'patient', []) == 'relato_espontaneo'


def test_fit_freezes_threshold_and_groups_and_round_trips(tmp_path):
    pytest.importorskip('numpy')
    module = api()
    corpus = Path(__file__).resolve().parents[1] / 'examples/anamneses_pt'
    train = module.read_dialogues(corpus / 'train.jsonl')
    valid = module.read_dialogues(corpus / 'valid.jsonl')
    test = module.read_dialogues(corpus / 'test.jsonl')
    model, report = module.fit_turn_types(train, valid)
    artifact = tmp_path / 'type.json'
    model.save(artifact)
    frozen = module.TurnTypeModel.load(artifact)

    assert (len(train), len(valid), len(test)) == (12, 6, 8)
    assert 1 / len(module.TURN_TYPES) < frozen.threshold <= 1
    assert report['fit']['validation']['classifier']['coverage'] >= 0.9
    assert module.evaluate_turn_types(frozen, test)['classifier']['n'] > 0
    with pytest.raises(ValueError, match='parti'):
        module.evaluate_turn_types(frozen, valid)
    row = next(module.iter_examples(test))
    args = row['text'], row['speaker'], row['history']
    assert frozen(*args) == model(*args)
    assert model(*args) in (*module.TURN_TYPES, None)


def test_cmas_export_includes_all_student_turns_and_preserves_context():
    module = api()
    path = Path(__file__).resolve().parents[1] / 'examples/anamneses_pt/test.jsonl'
    dialogues = module.read_dialogues(path)
    rows = list(module.iter_cmas_rows(dialogues))
    assert len(rows) == sum(
        turn['speaker'] == 'student' for dialogue in dialogues for turn in dialogue['turns']
    )
    assert all(row['language'] == 'pt' and row['speaker'] == 'student' for row in rows)
    assert any(row['tipo'] == 'outra_fala' and row['acts'] == [] for row in rows)
    assert any(len(row['acts']) > 1 for row in rows)
    assert any(turn['speaker'] == 'patient' for row in rows for turn in row['history'])
