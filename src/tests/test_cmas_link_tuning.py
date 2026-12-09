import json

import pytest

from motor.anamnese import COORDINATED_CONTEXT, classify_dialogue
from motor.model import parse_output

ROTEIRO = {'id': 'regressao', 'itens': [{'id': 'visual', 'slot': 'medical test'}]}
ADMIN = 'Posso acender a luminária para ler o formulário?'
VISUAL = [{'slot': 'medical test', 'value': 'visual acuity test', 'attributes': []}]


def question_type(text, speaker, history):
    return 'pergunta'


question_type.unit = 'segment'


def test_organization_filter_preserves_routing_and_removes_rubric_evidence():
    dialogue = {'dialogue_id': 'organization', 'turns': [
        {'id': '1', 'speaker': 'student', 'text': ADMIN},
    ]}
    default = classify_dialogue(dialogue, question_type, lambda *_: VISUAL, ROTEIRO)
    assert default['resumo_roteiro'][0]['status'] == 'investigado'
    guarded = classify_dialogue(dialogue, question_type, lambda *_: VISUAL, ROTEIRO,
                                cmas_context=COORDINATED_CONTEXT, room_organization_guard=True)
    turn, = guarded['turns']
    span, = turn['trechos']
    assert span['encaminhado_cmas'] and span['status_cmas'] == 'ok'
    assert turn['atos_cmas'] == span['atos_cmas'] == []
    assert span['atos_cmas_brutos'] == VISUAL
    assert guarded['resumo_roteiro'][0]['status'] == 'nao_identificado'


@pytest.mark.parametrize('text', [ADMIN, 'Indique em que parte do braço sentiu a dormência.'])
def test_invalid_json_stays_inconclusive_with_guard_enabled(text):
    dialogue = {'dialogue_id': 'invalid', 'turns': [{'id': '1', 'speaker': 'student', 'text': text}]}
    guarded = classify_dialogue(dialogue, question_type, lambda *_: parse_output('```[]```'), ROTEIRO,
                                room_organization_guard=True)
    span, = guarded['turns'][0]['trechos']
    assert span['encaminhado_cmas'] and span['status_cmas'] == 'inconclusivo'
    assert span['atos_cmas'] is None
    assert span['motivos'] == ['json_cmas_invalido']


def test_training_option_uses_runtime_limits_for_a_conditional_question():
    from motor.cmas_contextual_training import training_rows

    transcript = 'Se voltar a latejar, aponte onde está doendo.'
    dialogue = {'dialogue_id': 'conditional', 'contrast_group': 'conditional', 'turns': [
        {'id': '1', 'speaker': 'patient', 'text': 'Ainda dói o punho.', 'trechos': []},
        {'id': '2', 'speaker': 'student', 'text': transcript,
         'trechos': [{'inicio': 0, 'fim': len(transcript), 'acts': []}]},
    ]}
    row, = training_rows([dialogue], {}, student_scope=True)
    actual = []
    classify_dialogue(dialogue, question_type, lambda text, history: actual.append((text, history)) or [],
                      ROTEIRO, cmas_context=COORDINATED_CONTEXT, student_scope=True)
    assert actual == [(row['text'], row['history'])]


def test_normalized_duplicate_questions_and_contrast_families_are_reserved():
    from motor.cmas_link_training import reserve_selection, unique_questions

    same_family = [{'contrast_group': 'A', 'dialogue_id': 'D1'},
                   {'contrast_group': 'A', 'dialogue_id': 'D2'}]
    train, held_out = reserve_selection([*same_family, {'contrast_group': 'B', 'dialogue_id': 'D3'}], 1)
    assert {row['contrast_group'] for row in train}.isdisjoint(row['contrast_group'] for row in held_out)
    allowed = list(unique_questions([{'text': 'Desde quando está tossindo?'}, {'text': 'Tosse?' }],
                                    {'DESDE quando está tossindo!'}))
    assert allowed == [{'text': 'Tosse?'}]


def test_contrast_set_has_five_complete_targets_in_each_family():
    from pathlib import Path

    from motor.cmas_link_training import contrast_rows

    rows = list(contrast_rows(Path('configs/cmas_contrastes_r9.json'), {}))
    first = [r for r in rows if r['group_id'] == rows[0]['group_id']]
    assert len({r['group_id'] for r in rows}) == 30
    assert len(first) == 5
    assert first[0]['acts'] == [
        {'slot': 'symptom', 'value': 'wrist pain', 'attributes': ['since when check']},
        {'slot': 'symptom', 'value': 'thumb numbness', 'attributes': ['frequency check']},
    ]
    assert first[1]['acts'] == [{'slot': 'symptom', 'value': 'wrist pain',
                                 'attributes': ['since when check', 'frequency check']}]
    assert first[-1]['acts'] == []


def development_report(concept, link, valid=True, gate_fp=0, clinical_fp=0):
    return {'metrics': {'cmas': {'exact': {'slot_value_micro': {'f1': concept},
                                          'attribute_micro': {'f1': link}}},
                        'gate': {'fp': gate_fp}, 'diagnostics': {'unexpected_clinical_outputs': clinical_fp},
                        'unwarranted_acts': clinical_fp},
            'criteria': {'valid_cmas': {'passed': valid}, 'concept_f1': {'passed': False},
                         'attribute_f1': {'passed': False}}}


def test_checkpoint_selection_requires_both_gains_and_regressions_then_applies_ties():
    from motor.cmas_link_evaluation import choose_checkpoint

    r8 = development_report(.4, .38, clinical_fp=1)
    scores = {'r8': r8,
              '150': development_report(.49, .45),
              '150_guard': development_report(.49, .45),
              '300': development_report(.4, .54),
              '300_guard': development_report(.52, .57, valid=False)}
    assert choose_checkpoint(scores)[0] == '150_guard'
    scores['300_guard'] = development_report(.51, .45)
    assert choose_checkpoint(scores)[0] == '300_guard'
    scores['300_guard']['metrics']['gate']['fp'] = 1
    assert choose_checkpoint(scores)[0] == '150_guard'
    scores['150_guard'] = scores['150'] = development_report(.41, .38)
    assert choose_checkpoint(scores)[0] is None


def test_batch_replay_preserves_values_attributes_context_and_invalidity(monkeypatch):
    from contextlib import contextmanager
    from pathlib import Path

    from motor import pilot_pt
    from motor.anamnese import ANCHORED_CONTEXT
    from motor.model import build_messages

    questions = ['Indique de que lado dói o ombro e com que frequência a mão fica dormente.',
                 'Me diga se o cansaço apareceu antes da tosse.',
                 ADMIN, 'Há quanto tempo isso está acontecendo?']
    turns = [{'id': 'p', 'speaker': 'patient', 'text': 'Comentei sobre a tosse e o cansaço.'}]
    turns += [{'id': str(i), 'speaker': 'student', 'text': q} for i, q in enumerate(questions, 1)]
    dialogue = {'dialogue_id': 'batch-regression', 'turns': turns}
    outputs = [
        ('[{"slot":"symptom","value":"shoulder pain","attributes":["location check"]},'
         '{"slot":"symptom","value":"hand numbness","attributes":["frequency check"]}]'),
        '[{"slot":"symptom","value":"fatigue","attributes":["when check"]}]',
        '[{"slot":"medical test","value":"visual acuity test","attributes":[]}]',
        '```[]```',
    ]
    expected = {}
    prior = [{'speaker': 'patient', 'text': turns[0]['text']}]
    for text, output in zip(questions, outputs, strict=True):
        expected[json.dumps(build_messages(text, prior), ensure_ascii=False)] = output
        prior = [*prior[-1:], {'speaker': 'student', 'text': text}]

    @contextmanager
    def backend(*args):
        yield None

    def batch(_backend, messages, _tokens, _size):
        return [expected[json.dumps(prompt, ensure_ascii=False)] for prompt in messages]

    def single(text, history):
        return parse_output(expected[json.dumps(build_messages(text, history), ensure_ascii=False)])

    def type_model(text, speaker, history):
        return 'pergunta' if speaker == 'student' else 'relato_espontaneo'

    type_model.unit = 'segment'
    options = {'room_organization_guard': True}
    monkeypatch.setattr(pilot_pt, 'candidate_extractor', backend)
    outputs, _ = pilot_pt.predict_validation_checkpoint(
        Path('checkpoint'), {'candidate': (type_model, ANCHORED_CONTEXT)}, [dialogue], None, 2,
        inference={'candidate': options}, batch_generator=batch)
    sequential, _ = pilot_pt.predict_dialogues([dialogue], type_model, single, ANCHORED_CONTEXT, inference=options)
    assert outputs['candidate'] == sequential
    first, second, admin, invalid = sequential[0]['turns'][1:]
    assert [(act['value'], act['attributes']) for act in first['atos_cmas']] == [
        ('shoulder pain', ['location check']), ('hand numbness', ['frequency check'])]
    assert [a['value'] for a in second['atos_cmas']] == ['fatigue']
    assert admin['atos_cmas'] == []
    assert invalid['atos_cmas'] is None


def test_blind_freeze_links_the_three_checked_systems_to_the_selection_report(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from motor import cmas_link_evaluation as r9
    from motor.data import sha256
    from motor.pilot_pt import save_json

    jobs = {'candidato': 'new', 'r8': 'r5', 'bilingue_700': '700'}
    systems = {label: {'weights': tmp_path / tag / 'profile.safetensors',
                       'type_model': tmp_path / 'type.json', 'aliases': tmp_path / 'v4.json',
                       'context': 'duas_falas'} for label, tag in jobs.items()}
    args = SimpleNamespace(**{name: tmp_path / f'{name}.json'
                              for name in ('packet', 'first', 'second', 'reconciled', 'alias_review')})
    for name in ('packet', 'first', 'second', 'reconciled', 'alias_review'):
        save_json(getattr(args, name), {})
    save_json(tmp_path / 'selecao.json', {'selected': '150_guard', 'validation_sha256': 'reserved'})
    monkeypatch.setattr(r9, 'ARTIFACTS', tmp_path)
    monkeypatch.setattr(r9, 'blind_identity', lambda: (
        systems, {'selection_report_sha256': 'file', 'protocol': {'blind_packet_sha256': sha256(args.packet)}},
    ))
    monkeypatch.setattr(r9.pilot_pt, 'run_spec', lambda weights, *_: {'tag': weights.parent.name})
    monkeypatch.setattr(r9.pilot_profiles, 'profile_training_groups', lambda _: [])

    def check_manifest(args, report, protocol, type_paths, aliases, *, additional_training_groups):
        assert report['selection'] == {name: {'tag': tag} for name, tag in jobs.items()}
        assert report['validation_sha256'] == 'reserved'
        assert protocol['comparison'] == 'cmas_vinculo_r9'

    monkeypatch.setattr(r9.pilot_pt, 'freeze_annotations', check_manifest)
    r9.freeze_blind(args)
    save_json(args.packet, {'changed': True})
    monkeypatch.setattr(r9, 'blind_identity', lambda: (
        systems, {'selection_report_sha256': 'file', 'protocol': {'blind_packet_sha256': 'other-hash'}},
    ))
    with pytest.raises(ValueError, match='pacote cego reservado'):
        r9.freeze_blind(args)


def test_unseen_question_fingerprint_detects_copy_across_ids_and_punctuation():
    from motor.cmas_link_evaluation import reference_fingerprints

    def reference(dialogue_id, text):
        return [{'dialogue_id': dialogue_id, 'contrast_group': dialogue_id, 'turns': [
            {'id': 'other', 'speaker': 'student', 'text': text,
             'trechos': [{'inicio': 0, 'fim': len(text), 'acts': []}]},
        ]}]

    first = reference_fingerprints(reference('development', 'Pode abrir a janela para mim?'))
    second = reference_fingerprints(reference('blind', 'PODE abrir a janela para mim!'))
    assert first['question_sha256'] == second['question_sha256']
    assert first['groups'] != second['groups']
    assert 'pode abrir' not in json.dumps(first).lower()


def test_ablation_fixtures_exercise_the_guard_and_a_coordinated_clinical_request():
    from pathlib import Path

    from motor.cmas_administrative_scope import filter_room_organization
    from motor.cmas_coordination import inquiry_parts
    from motor.pilot_pt import check_annotations, read_segment_dialogues

    rows = read_segment_dialogues(Path('examples/classificacao_piloto/regressao_vinculo_r9.jsonl'))
    assert check_annotations(rows) == 4
    admin, clinical = rows[:3], rows[3]
    assert all(filter_room_organization(d['turns'][-1]['text'], VISUAL) == [] for d in admin)
    clinical_question = clinical['turns'][-1]['text']
    assert inquiry_parts(clinical_question)
    assert filter_room_organization(clinical_question, VISUAL) == VISUAL
