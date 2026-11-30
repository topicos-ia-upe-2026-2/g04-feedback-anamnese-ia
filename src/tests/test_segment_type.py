import json

import pytest

from motor.segment_type import (
    fit_segment_model,
    read_segment_dialogues,
    score_critical,
    score_question_spans,
    select_threshold,
    validate_disjoint,
)
from motor.turn_type import TURN_TYPES, TurnTypeModel, segment_feature_counts


def example(identifier, group, text, spans, speaker='student', **attrs):
    turn = {'id': '1', 'speaker': speaker, 'text': text, 'trechos': spans, **attrs}
    return {'dialogue_id': identifier, 'contrast_group': group, 'turns': [turn]}


def span(start, end, label):
    return {'inicio': start, 'fim': end, 'tipo': label}


def write_dialogues(path, dialogues):
    path.write_text(''.join(json.dumps(dialogue) + '\n' for dialogue in dialogues))


def test_offsets_cover_original_text_and_reject_unlabeled_content(tmp_path):
    path = tmp_path / 'corpus.jsonl'
    text = '   Foi ontem.   Mas será grave?   '
    first = (text.index('F'), text.index('. ') + 1)
    second = (text.index('M'), text.index('?') + 1)
    dialogues = [example('a', 'contraste_a', text, [span(*first, 'resposta'), span(*second, 'pergunta')])]
    write_dialogues(path, dialogues)
    assert read_segment_dialogues(path) == dialogues

    dialogues[0]['turns'][0]['trechos'].pop(0)
    write_dialogues(path, dialogues)
    with pytest.raises(ValueError, match='cobrir'):
        read_segment_dialogues(path)


def test_contrast_families_cannot_cross_partitions():
    train = [example('a', 'mesmo', 'Oi.', [span(0, 3, 'outra_fala')])]
    validation = [example('b', 'mesmo', 'Olá.', [span(0, 4, 'outra_fala')])]
    with pytest.raises(ValueError, match='contraste'):
        validate_disjoint(train, validation)


def test_threshold_prioritizes_student_questions_before_average_f1():
    reports = {
        0.30: {'coverage': .94, 'macro_f1': .81, 'student_questions': {'recall': .9, 'false_rate': .1}},
        0.40: {'coverage': .95, 'macro_f1': .88, 'student_questions': {'recall': .8, 'false_rate': .0}},
        0.50: {'coverage': .80, 'macro_f1': .90, 'student_questions': {'recall': 1., 'false_rate': .0}},
    }
    assert select_threshold(reports) == .30
    with pytest.raises(ValueError, match='cobertura'):
        select_threshold({.50: reports[.50]})


def test_segment_features_distinguish_a_citation_from_a_request():
    quoted = segment_feature_counts('Ela disse: “Quem está aí?” e saiu.', 'patient', [])
    clinical = segment_feature_counts('Minha filha perguntou: “A febre voltou?”.', 'patient', [])
    request = segment_feature_counts('Fale um pouco sobre seu sono.', 'student', [])
    assert quoted['quoted-question'] == 1
    assert quoted['question-mark'] == 0
    assert quoted['clinical-report'] == 0
    assert clinical['clinical-report'] == 1
    assert clinical['question-mark'] == 0
    assert request['request-shape'] == 1


def test_segment_features_use_reporting_context_and_explicit_request():
    text = 'Quando deito, fico com chiado no peito.'
    spontaneous = segment_feature_counts(text, 'patient', [{'speaker': 'student', 'text': 'Pode entrar.'}])
    responsive = segment_feature_counts(text, 'patient', [{'speaker': 'student', 'text': 'Quando o peito chia?'}])
    assert spontaneous['unprompted-clinical-report'] == 1
    assert responsive['unprompted-clinical-report'] == 0
    assert responsive['clinical-report'] == 1
    assert segment_feature_counts('A enfermeira comentou que eu estava rouca.', 'patient', [])['reported-speech'] == 1
    assert segment_feature_counts('Mostre onde dói.', 'student', [])['request-shape'] == 1
    assert segment_feature_counts('Quero entender primeiro o contexto.', 'student', [])['request-shape'] == 0


def test_v2_serialization_keeps_unit_and_frozen_inputs(tmp_path):
    model = TurnTypeModel({}, {}, [1, 0, 0, 0], .3, {}, unit='segment', experiment={'test': 'hash'})
    path = tmp_path / 'artifact.json'
    model.save(path)
    restored = TurnTypeModel.load(path)
    assert restored.unit == 'segment'
    assert restored.experiment == {'test': 'hash'}
    assert restored('Você está bem?', 'student', []) == 'pergunta'


def test_interrupted_case_is_correct_when_the_type_remains_inconclusive():
    text = 'Quando começou [inaudível]'
    dialogue = example('a', 'a', text, [span(0, len(text), None)], qualidade='inaudivel')
    model = TurnTypeModel({}, {}, [2, 0, 0, 0], .3, {}, unit='segment')
    result = score_critical([dialogue], model)
    assert result['passed'] == result['total'] == 1


def test_student_span_metrics_count_missing_second_question_and_extra_forwarding():
    expected = {'speaker': 'student', 'text': 'Pode? Será? Sim.',
                'trechos': [span(0, 5, 'pergunta'), span(6, 11, 'pergunta')]}
    actual = {'trechos': [
        {**span(0, 5, 'pergunta'), 'status_cmas': 'ok'},
        {**span(6, 11, 'outra_fala'), 'status_cmas': 'nao_aplicavel'},
        {**span(12, 16, 'pergunta'), 'status_cmas': 'ok'},
    ]}
    scores = score_question_spans([(expected, actual)])
    assert scores == {'gold': 2, 'forwarded': 2, 'matched': 1, 'precision': .5, 'recall': .5}


def test_fit_does_not_need_test_labels():
    pytest.importorskip('numpy')
    texts = ('Você fuma?', 'Sim.', 'Também tive febre.', 'Boa tarde.')
    train = [example('train-' + str(i), 'train-' + str(i), text, [span(0, len(text), label)],
                     'student' if i in (0, 3) else 'patient')
             for i, (text, label) in enumerate(zip(texts, TURN_TYPES))]
    val_texts = ('Você tossiu?', 'Foi.', 'Também tive calafrios.', 'Bom dia.')
    valid = [example('val-' + str(i), 'val-' + str(i), text, [span(0, len(text), label)],
                     'student' if i in (0, 3) else 'patient')
             for i, (text, label) in enumerate(zip(val_texts, TURN_TYPES))]
    model, selection = fit_segment_model(train, valid, {'test': 'digest'})
    assert model.unit == 'segment'
    assert model.experiment == {'test': 'digest'}
    assert selection['validation']['coverage'] >= .90
