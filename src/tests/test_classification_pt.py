import pytest

from motor import anamnese
from motor.model import parse_output

RUBRIC = {'id': 'teste', 'itens': [{'id': 'sintoma', 'slot': 'symptom'}]}


def segment_model(text, speaker, history):
    return 'pergunta' if speaker == 'student' else 'resposta'


segment_model.unit = 'segment'


def test_text_preserves_offsets_meaning_and_valid_evidence():
    original = (
        '\ufeffEntrevistadora: Você na\u0303o tomou\r\n\t0,5 mg, p. ex. ontem?\r\n'
        'Paciente: Ela disse “Tomou?” e eu disse que na\u0303o.\r\n'
        'Médico(a): [interrompido]. E a tosse? Algo mais?\r\n'
        'Falante indefinido: [inaudi\u0301vel]\r\n'
    )
    calls = []

    def extract(text, history):
        calls.append((text, history))
        if text == 'Algo mais?':
            return parse_output('[')
        return [{'slot': 'symptom', 'value': 'cough', 'attributes': []}]

    source = anamnese.parse_text_dialogue(original, 'teste')
    result = anamnese.classify_dialogue(source, segment_model, extract, RUBRIC)
    assert result['texto_original'] == original
    assert result['status_analise'] == 'inconclusivo'
    assert [text for text, _ in calls] == [
        'Você não tomou 0,5 mg, p. ex. ontem?', 'E a tosse?', 'Algo mais?',
    ]
    assert calls[1][1][-1]['text'] == 'Ela disse “Tomou?” e eu disse que não.'
    for turn in result['turns']:
        for chunk in turn['trechos']:
            span = chunk['origem']
            assert original[span['inicio']:span['fim']] == chunk['text']
    assert result['turns'][3]['motivos'] == ['fala_inaudivel', 'falante_indefinido']
    assert result['resumo_roteiro'][0]['status'] == 'investigado'
    missing = {'id': 'teste', 'itens': [{'id': 'tratamento', 'slot': 'medication'}]}
    assert anamnese.classify_dialogue(source, segment_model, extract, missing)[
        'resumo_roteiro'][0]['status'] == 'inconclusivo'


@pytest.mark.parametrize('text, line', [
    ('  sem fala anterior', 1),
    ('Estudante: Oi.\nEquipe: Bom dia.', 2),
    ('Paciente: Tudo bem.\r\ntexto solto', 2),
    ('Paciente: Tudo bem.\n\u2028  \ntexto solto', 4),
])
def test_malformed_text_identifies_line(text, line):
    with pytest.raises(ValueError, match=f'Linha {line}, coluna'):
        anamnese.parse_text_dialogue(text, 'teste')


def test_candidate_context_uses_only_immediately_preceding_same_turn_span():
    source = anamnese.parse_text_dialogue(
        'Estudante: Oi.\nPaciente: Ontem à noite.\n'
        'Estudante: Você falou da tontura. E quanto tempo durou? [interrompido]. E voltou?',
        'teste',
    )
    result = {}

    def extract(text, history):
        result[text] = [row['text'] for row in history]
        return []

    anamnese.classify_dialogue(source, segment_model, extract, RUBRIC, cmas_context='mesma_fala')
    assert result['E quanto tempo durou?'] == ['Ontem à noite.', 'Você falou da tontura.']
    assert result['E voltou?'] == ['Oi.', 'Ontem à noite.']


def test_translation_checks_decimal_order_units_and_negation():
    from motor import prepare_pt

    source = prepare_pt.translation_request('d', '1', 'doctor', "Didn't you take 0.5 mg before 2 mL?")
    for translation in ('Você tomou 0,5 mg antes de 2 mL?', 'Não tomou 2 mL antes de 0,5 mg?',
                        'Não tomou 0,5 g antes de 2 mL?', 'Não tomou 0,05 mg antes de 2 mL?'):
        assert prepare_pt.translation_issues(source['source_text'], translation)
    assert not prepare_pt.translation_issues(
        source['source_text'], 'Você não tomou 0,5 mg antes de 2 mL?',
    )


def test_paired_training_inherits_labels_only_when_a_question_is_aligned():
    from motor.prepare_pt import segment_training_rows

    act = {'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']}
    rows = [
        {'dialogue_id': 'd', 'uid': '1', 'text': 'How long has the cough lasted?', 'acts': [act]},
        {'dialogue_id': 'd', 'uid': '2', 'text': 'Cough? Fever?', 'acts': [act]},
        {'dialogue_id': 'd', 'uid': '3', 'text': 'Yes. Let me write this down.', 'acts': []},
    ]
    eligible, excluded = segment_training_rows(rows)
    assert [row['uid'] for row in eligible] == ['1']
    assert eligible[0]['acts'] == [act]
    assert excluded == 2


def test_evaluation_charges_bad_spans_and_separates_failed_gates_from_invalid_cmas():
    from motor.pilot_pt import score_dialogues

    gold = anamnese.parse_text_dialogue(
        'Estudante: Oi. E a tosse?\nPaciente: Sim.', 'teste',
    )
    symptom = {'slot': 'symptom', 'value': 'cough', 'attributes': []}
    turns = gold['turns']
    turns[0]['trechos'] = [
        {'inicio': 0, 'fim': 3, 'tipo': 'outra_fala'},
        {'inicio': 4, 'fim': 14, 'tipo': 'pergunta', 'acts': [symptom]},
    ]
    turns[1]['trechos'] = [{'inicio': 0, 'fim': 4, 'tipo': 'resposta'}]

    def classify(text, *args):
        return None if text == 'Sim.' else 'pergunta'

    def extract(text, history):
        return parse_output('[') if text == 'E a tosse?' else [symptom]

    classify.unit = 'segment'
    result = anamnese.classify_dialogue(gold, classify, extract, RUBRIC)
    report = score_dialogues([gold], [result], {})
    assert report['gate']['tp'] == 1
    assert report['gate']['fp'] == 1
    assert report['coverage'] == pytest.approx(2 / 3)
    assert report['cmas']['attempts'] == 2
    assert report['cmas']['invalid'] == 1
    assert report['cmas']['exact']['slot_value_micro']['fp'] == 1
    assert report['cmas']['exact']['slot_value_micro']['fn'] == 1


def test_equivalences_respect_category_and_context_promotion_compares_hallucinations():
    from motor.pilot_pt import equivalent_acts, prefer_same_turn

    acts = [{'slot': 'symptom', 'value': 'Dyspnea', 'attributes': []},
            {'slot': 'medical history', 'value': 'dyspnea', 'attributes': []}]
    aligned = equivalent_acts(acts, {('symptom', 'dyspnea'): 'shortness of breath'})
    assert [row['value'] for row in aligned] == ['shortness of breath', 'dyspnea']

    def report(hits, errors, invalid=0):
        return {
            'cmas': {'invalid': invalid, 'exact': {
                'slot_value_micro': {'fp': errors, 'tp': hits}, 'attribute_micro': {'fp': errors, 'tp': hits},
            }},
            'slices': {'same_turn': {'cmas': {'exact': {
                'slot_value_micro': {'tp': hits}, 'attribute_micro': {'tp': hits},
            }}}},
        }

    assert prefer_same_turn(report(1, 0), report(2, 0))
    assert not prefer_same_turn(report(1, 0), report(2, 1))
    assert not prefer_same_turn(report(1, 0), report(1, 0))
    assert not prefer_same_turn(report(1, 0), report(2, 0, 1))


def test_review_keeps_the_blind_source_and_requires_explicit_reconciliation(tmp_path):
    import json

    from motor.data import sha256
    from motor.pilot_pt import compare_reviews, read_review, review_packet

    draft = anamnese.parse_text_dialogue('Estudante: E a tosse?', 'novo')
    draft['contrast_group'] = 'grupo'
    draft['turns'][0]['trechos'] = [{'inicio': 0, 'fim': 10, 'tipo': 'pergunta', 'acts': []}]
    blind = review_packet([draft])
    assert 'trechos' not in blind[0]['turns'][0]
    source = tmp_path / 'blind.json'
    source.write_text(json.dumps(blind))

    def review(path, reviewer, edits=()):
        content = [{**blind[0], 'turns': [
            {**blind[0]['turns'][0], 'speaker': 'student', 'trechos': [
                {**draft['turns'][0]['trechos'][0], **dict(edits)},
            ]},
        ]}]
        path.write_text(json.dumps({'reviewer_id': reviewer, 'human': True, 'blind': True,
                                    'source_sha256': sha256(source), 'dialogues': content}))
        return read_review(path, source)

    first = review(tmp_path / 'one.json', 'r1')
    second = review(tmp_path / 'two.json', 'r2', [('acts', [
        {'slot': 'symptom', 'value': 'cough', 'attributes': []},
    ])])
    assert compare_reviews(first['dialogues'], second['dialogues']) == ['novo/1']
    edited = json.loads((tmp_path / 'two.json').read_text())
    edited['dialogues'][0]['turns'][0]['text'] = 'E o sono?'
    path = tmp_path / 'changed.json'
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match='transcrição'):
        read_review(path, source)


def test_same_turn_candidate_preserves_history_for_a_generic_transition():
    source = anamnese.parse_text_dialogue(
        'Paciente: Ontem fiquei tonto.\nEstudante: Certo, vou anotar. E quanto tempo durou?', 'teste',
    )
    histories = {}

    def extract(text, history):
        histories[text] = [row['text'] for row in history]
        return []

    anamnese.classify_dialogue(source, segment_model, extract, RUBRIC, cmas_context='mesma_fala')
    assert histories['E quanto tempo durou?'] == ['Ontem fiquei tonto.']


def test_pilot_corpus_is_disjoint_and_has_no_labels_in_blind_packet():
    import json

    from motor.pilot_pt import EXAMPLES, LEGACY_DATA, check_annotations, review_packet
    from motor.segment_type import read_segment_dialogues, validate_disjoint

    valid = read_segment_dialogues(EXAMPLES / 'valid.jsonl', allow_inconclusive=True)
    draft = read_segment_dialogues(EXAMPLES / 'test_draft.jsonl', allow_inconclusive=True)
    assert len(draft) == 24 and check_annotations(draft) == 100
    assert check_annotations(valid) >= 1
    training = read_segment_dialogues(LEGACY_DATA / 'train.jsonl')
    extra = read_segment_dialogues(EXAMPLES / 'train_extra.jsonl')
    validate_disjoint(training + extra, valid, draft)
    packet = json.loads((EXAMPLES / 'pacote_cego.json').read_text())
    assert packet == review_packet(draft)
    assert all('trechos' not in turn for dialogue in packet for turn in dialogue['turns'])


def test_freeze_check_requires_two_distinct_reviewers_and_divergence_notes():
    from motor.pilot_pt import verify_reconciliation

    reference = {'dialogue_id': 'caso', 'turns': [{'id': '1', 'speaker': 'student', 'trechos': []}]}
    changed = {'dialogue_id': 'caso', 'turns': [{'id': '1', 'speaker': 'patient', 'trechos': []}]}
    first = {'reviewer_id': 'a', 'dialogues': [reference]}
    second = {'reviewer_id': 'b', 'dialogues': [changed]}
    reconciliation = {'dialogues': [reference], 'resolutions': {'caso/1': 'A voz era do estudante.'}}

    verify_reconciliation(first, second, reconciliation)
    with pytest.raises(ValueError, match='pessoas distintas'):
        verify_reconciliation(first, first, reconciliation)
    with pytest.raises(ValueError, match='divergência'):
        verify_reconciliation(first, second, {**reconciliation, 'resolutions': {}})


def test_frozen_evaluation_is_one_time_and_rejects_changed_artifacts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from motor.data import sha256
    from motor.pilot_pt import (
        ALIASES,
        CONFIG,
        EXAMPLES,
        evaluate_frozen,
        protocol_hashes,
        review_packet,
        save_json,
        test_identity,
    )
    from motor.segment_type import read_segment_dialogues

    frozen = tmp_path / 'frozen'
    frozen.mkdir()
    rows = read_segment_dialogues(EXAMPLES / 'test_draft.jsonl', allow_inconclusive=True)
    assert len(review_packet(rows)) == 24
    save_json(frozen / 'reference.json', rows)
    current = EXAMPLES.parents[1] / 'configs/tipo_trechos_pt_referencia.json'
    expanded = EXAMPLES.parents[1] / 'configs/tipo_trechos_pt_v1.json'
    selection = {'current': {'weights': 'fake.safetensors', 'type_model_sha256': sha256(current)}}
    report = tmp_path / 'validation.json'
    save_json(report, {'selection': selection})
    save_json(frozen / 'manifest.json', {
        'protocol': protocol_hashes(CONFIG, ALIASES),
        'reference_sha256': sha256(frozen / 'reference.json'),
        'validation_report_sha256': sha256(report), 'selection': selection, 'test_identity': test_identity(rows),
    })
    monkeypatch.setattr('motor.pilot_pt.EVALUATED_TESTS', tmp_path / 'registry')
    args = SimpleNamespace(frozen=frozen, validation_report=report, reference_type=current,
                           type_model=expanded, config=CONFIG, aliases=ALIASES, reference_adapter=tmp_path)
    monkeypatch.setattr('motor.pilot_pt.pinned_model_path', lambda: 'fake')

    def evaluate_model(path, spec, classifier, dialogues, aliases, model_path):
        assert dialogues == rows
        return {'macro_f1': .89, 'gate': {'precision': 1, 'recall': 1}, 'coverage': 1,
                'cmas': {'exact': {'slot_value_micro': {'f1': .7}, 'attribute_micro': {'f1': .6}},
                         'valid_rate': 1}}

    monkeypatch.setattr('motor.pilot_pt.evaluate_spec', evaluate_model)
    original = report.read_bytes()
    report.write_text('{}')
    with pytest.raises(ValueError, match='seleção congelada mudou'):
        evaluate_frozen(args)
    report.write_bytes(original)
    evaluate_frozen(args)
    from motor.pilot_pt import read_json

    decision = read_json(frozen / 'results.json')['results']['current']
    assert decision['decision'] == 'revisao_assistida'
    assert not decision['criteria']['type_macro_f1']['passed']
    with pytest.raises(ValueError, match='já foi registrada'):
        evaluate_frozen(args)
    duplicate = tmp_path / 'duplicate'
    duplicate.mkdir()
    for name in ('manifest.json', 'reference.json'):
        (duplicate / name).write_bytes((frozen / name).read_bytes())
    args.frozen = duplicate
    with pytest.raises(ValueError, match='já foi registrada'):
        evaluate_frozen(args)


def test_validation_reuses_identical_requests_and_keeps_invalid_results(monkeypatch):
    from contextlib import nullcontext
    from pathlib import Path

    from motor.pilot_pt import evaluate_validation_checkpoint

    dialogue = anamnese.parse_text_dialogue('Estudante: E a tosse?', 'teste')
    dialogue['turns'][0]['trechos'] = [
        {'inicio': 0, 'fim': 10, 'tipo': 'pergunta', 'acts': []},
    ]
    monkeypatch.setattr('motor.pilot_pt.candidate_extractor', lambda *args: nullcontext(None))

    def batch(backend, messages, max_tokens, batch_size):
        assert len(messages) == 1 and max_tokens == 192
        return ['[']

    monkeypatch.setattr('motor.pilot_pt.generate_batch', batch)
    configs = {'a': (segment_model, 'duas_falas'), 'b': (segment_model, 'mesma_fala')}
    reports = evaluate_validation_checkpoint(Path('adapter'), configs, [dialogue], {}, 'model', 8)
    assert reports['a']['cmas']['invalid'] == reports['b']['cmas']['invalid'] == 1
    assert 'seconds_per_dialogue' not in reports['a']


def test_cli_dispatches_marked_text_and_keeps_windows_line_breaks(tmp_path, capsys, monkeypatch):
    import json
    import sys

    original = 'Estudante: Você não tomou\r\n  0,5 mL ontem?\r\n'
    input_path, rubric = tmp_path / 'transcricao', tmp_path / 'roteiro.json'
    input_path.write_bytes(original.encode('utf-8'))
    rubric.write_text(json.dumps(RUBRIC))
    monkeypatch.setattr(anamnese.TurnTypeModel, 'load', lambda path: segment_model)
    monkeypatch.setattr(anamnese, 'local_extractor', lambda adapter: lambda *args: [])
    monkeypatch.setattr(sys, 'argv', ['anamnese', str(input_path), '--roteiro', str(rubric),
                                     '--type-model', 'tipo.json', '--adapter', 'modelo'])
    anamnese.main()
    result = json.loads(capsys.readouterr().out)
    assert result['dialogue_id'] == 'transcricao'
    assert result['texto_original'] == original
    assert result['turns'][0]['trechos'][0]['text'] == 'Você não tomou\r\n  0,5 mL ontem?'


def test_candidate_extractor_accepts_checkpoint_relative_to_workspace(tmp_path, monkeypatch):
    from pathlib import Path

    from motor.experiment_pt import candidate_extractor

    monkeypatch.chdir(tmp_path)
    adapter = Path('artifacts/example')
    adapter.mkdir(parents=True)
    (adapter / 'adapter_config.json').write_text('{}')
    (adapter / '0000100_adapters.safetensors').write_bytes(b'checkpoint')

    def load(*, adapter_path, model_path):
        return (Path(adapter_path) / 'adapters.safetensors').read_bytes()

    monkeypatch.setattr('motor.experiment_pt.MLXExtractor', load)
    with candidate_extractor(adapter, '0000100_adapters.safetensors', 'fake') as extracted:
        assert extracted == b'checkpoint'


def test_scoring_preserves_original_speaker_and_classifies_only_indirect_questions():
    from motor.pilot_pt import run_dialogues

    dialogue = anamnese.parse_text_dialogue(
        'Estudante: Olá. Conte se sentiu tosse. Me diga quando começou.', 'teste',
    )
    turn = dialogue['turns'][0]
    turn['source_role'] = None
    turn['trechos'] = [
        {'inicio': 0, 'fim': 4, 'tipo': 'outra_fala'},
        {'inicio': 5, 'fim': 25, 'tipo': 'pergunta', 'acts': []},
        {'inicio': 26, 'fim': len(turn['text']), 'tipo': 'pergunta', 'acts': []},
    ]
    calls = []

    def extract(text, history):
        calls.append(text)
        return []

    scored = run_dialogues([dialogue], segment_model, extract, {}, 'duas_falas')
    assert calls == []
    assert scored['gate']['fn'] == 2
    assert scored['slices']['indirect']['gold_spans'] == 2
    assert scored['slices']['noise']['gold_spans'] == 3


def test_translation_review_queue_cannot_be_mistaken_for_a_confirmation(tmp_path):
    import json

    from motor.prepare_pt import translation_request, translations_from_file

    request = translation_request('d', '1', 'doctor', 'Did you take 0.5 mg?')
    queue = tmp_path / 'queue.jsonl'
    row = dict(request, translation='Você tomou 0,5 mg?', revisada=False)
    queue.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='revisada'):
        translations_from_file(queue, [request], confirmed=True)
    queue.write_text(json.dumps(dict(row, revisada=True)) + '\n')
    assert translations_from_file(queue, [request], confirmed=True) == {('d', '1'): row['translation']}


def test_accents_in_abbreviations_and_requests_do_not_change_boundaries():
    import unicodedata

    from motor.segments import split_segments

    text = 'Veja a pág. três, você pode conferir?'
    original = unicodedata.normalize('NFD', text)
    canonical = [text[start:end] for start, end in split_segments(text)]
    normalized = [unicodedata.normalize('NFC', original[start:end]) for start, end in split_segments(original)]
    assert canonical == normalized == ['Veja a pág. três,', 'você pode conferir?']


@pytest.mark.parametrize(('lead', 'question'), [
    ('Quero entender a dormência nos dedos.', 'E dura quanto tempo?'),
    ('Vou anotar a coceira.', 'Quanto tempo durou?'),
])
def test_revised_context_recovers_named_referent_in_natural_followups(lead, question):
    source = anamnese.parse_text_dialogue(
        f'Estudante: Queria saber mais.\nPaciente: Começou ontem.\nEstudante: {lead} {question}',
        'contexto',
    )
    received = {}

    def extract(text, history):
        received[text] = [turn['text'] for turn in history]
        return []

    anamnese.classify_dialogue(source, segment_model, extract, RUBRIC, cmas_context='mesma_fala_v2')
    assert received[question] == ['Começou ontem.', lead]
    anamnese.classify_dialogue(source, segment_model, extract, RUBRIC, cmas_context='mesma_fala')
    assert received[question] == ['Queria saber mais.', 'Começou ontem.']


@pytest.mark.parametrize('lead', ['Vou anotar.', 'Vou anotar isso.', 'Vou anotar a resposta.',
                                  'Vou anotar o que você disse.'])
def test_revised_context_keeps_history_for_generic_notes(lead):
    source = anamnese.parse_text_dialogue(
        f'Estudante: Quando começou?\nPaciente: Ontem.\nEstudante: {lead} E dura quanto tempo?',
        'contexto',
    )
    received = {}

    def extract(text, history):
        received[text] = [turn['text'] for turn in history]
        return []

    anamnese.classify_dialogue(source, segment_model, extract, RUBRIC, cmas_context='mesma_fala_v2')
    assert received['E dura quanto tempo?'] == ['Quando começou?', 'Ontem.']


def test_revised_aliases_match_rubric_and_preserve_raw_extraction():
    from motor.pilot_pt import ALIASES, load_aliases

    aliases = load_aliases(str(ALIASES.with_name('cmas_equivalencias_v2.json')))
    source = anamnese.parse_text_dialogue(
        'Estudante: E as palpitações? E o gosto amargo? Bebe café? Tem algum problema na vista?',
        'conceitos',
    )
    acts = [
        {'slot': 'symptom', 'value': 'palpitation', 'attributes': []},
        {'slot': 'symptom', 'value': 'taste of bitterness', 'attributes': []},
        {'slot': 'habit', 'value': 'coffee', 'attributes': []},
        {'slot': 'symptom', 'value': 'vision problem', 'attributes': []},
    ]
    rubric = {'id': 'teste', 'itens': [
        {'id': 'palpitacoes', 'slot': 'symptom', 'value': 'palpitations'},
        {'id': 'gosto', 'slot': 'symptom', 'value': 'bitter taste'},
        {'id': 'cafe', 'slot': 'habit', 'value': 'coffee consumption'},
        {'id': 'sintoma_cafe', 'slot': 'symptom', 'value': 'coffee consumption'},
        {'id': 'embaçada', 'slot': 'symptom', 'value': 'blurred vision'},
    ]}
    values = iter(acts)
    result = anamnese.classify_dialogue(
        source, segment_model, lambda *args: [next(values)], rubric, cmas_aliases=aliases,
    )
    assert result['turns'][0]['atos_cmas'] == acts
    assert [item['id'] for item in result['resumo_roteiro'] if item['status'] == 'investigado'] == [
        'palpitacoes', 'gosto', 'cafe',
    ]


@pytest.mark.parametrize(('lead', 'question', 'explicit'), [
    ('Vou anotar a coceira.', 'Quanto tempo durou?', 'What was the duration of the itching?'),
    ('Vou registrar o enjoo.', 'E dura quanto tempo?', 'What is the duration of the nausea?'),
    ('Vou anotar a coceira e a tosse.', 'Quanto tempo durou?', None),
    ('Vou anotar o que você disse.', 'Quanto tempo durou?', None),
    ('Vou anotar a coceira.', 'Quando começou?', None),
    ('Vou anotar a coceira.', 'Quanto tempo durou a tosse?', None),
])
def test_explicit_duration_only_rewrites_an_unambiguous_referent(lead, question, explicit):
    from motor.pilot_pt import ALIASES, load_aliases

    aliases = load_aliases(ALIASES.with_name('cmas_equivalencias_v2.json'))
    original = f'Estudante: {lead} {question}'
    source = anamnese.parse_text_dialogue(original, 'duracao')
    calls = []

    def extract(text, history):
        calls.append((text, history))
        return []

    result = anamnese.classify_dialogue(
        source, segment_model, extract, RUBRIC, cmas_context='mesma_fala_duracao', cmas_aliases=aliases,
    )
    assert calls[-1][0] == (explicit or question)
    if explicit:
        assert calls[-1][1][-1]['text'] == lead
    segment = result['turns'][0]['trechos'][-1]
    assert segment['text'] == question and segment['encaminhado_cmas']
    assert original[segment['origem']['inicio']:segment['origem']['fim']] == question


def test_itch_equivalence_is_category_specific():
    from motor.pilot_pt import ALIASES, equivalent_acts, load_aliases

    aliases = load_aliases(ALIASES.with_name('cmas_equivalencias_v3.json'))
    base = {'value': 'itch', 'attributes': ['duration check']}
    acts = [dict(base, slot='symptom'), dict(base, slot='habit')]
    aligned = equivalent_acts(acts, aliases)
    assert [act['value'] for act in aligned] == ['itching', 'itch']
    assert [act['attributes'] for act in aligned] == [['duration check'], ['duration check']]


@pytest.mark.parametrize(('source', 'text', 'retry'), [
    ('Estudante: Quando começou a visão embaçada?', 'Quando começou a visão embaçada?',
     'Quando começou a visão embaçada? [Clinical term: blurred vision.]'),
    ('Estudante: Vou voltar à visão embaçada. Em qual olho?', 'Em qual olho?',
     'Em qual olho? [Clinical term: blurred vision.]'),
    ('Estudante: Quando começou a visão embaçada e a tosse?', 'Quando começou a visão embaçada e a tosse?', None),
])
def test_named_concept_retry_uses_literal_unambiguous_terms(source, text, retry):
    calls = []
    original = {'slot': 'symptom', 'value': 'vision problem', 'attributes': ['when check']}
    corrected = dict(original, value='blurred vision')

    def extract(question, history):
        calls.append(question)
        return [corrected if question == retry else original]

    output = anamnese.classify_dialogue(
        anamnese.parse_text_dialogue(source, 'conceito'), segment_model, extract, RUBRIC,
        cmas_context='conceito_explicito',
    )
    span = output['turns'][0]['trechos'][-1]
    assert span['atos_cmas'] == [corrected if retry else original]
    assert calls[-2:] == [text, retry] if retry else calls[-1:] == [text]
    assert source[span['origem']['inicio']:span['origem']['fim']] == text


@pytest.mark.parametrize(('first', 'second', 'count'), [
    ('pruritus', 'itching', 1),
    ('wheez', 'wheezing', 2),
    ('wheez', 'different_attributes', 2),
    ('wheez', 'invalid', 2),
])
def test_concept_retry_keeps_matching_or_safer_first_output(first, second, count):
    first_act = {'slot': 'symptom', 'value': first, 'attributes': ['location check']}
    calls = []

    def extract(question, history):
        calls.append(question)
        if len(calls) == 1:
            return [first_act]
        if second == 'invalid':
            return parse_output('broken')
        if second == 'different_attributes':
            return [dict(first_act, value='itching', attributes=['when check'])]
        return [dict(first_act, value=second)]

    output = anamnese.classify_dialogue(
        anamnese.parse_text_dialogue('Estudante: Onde apareceu a coceira?', 'conceito'),
        segment_model, extract, RUBRIC, cmas_context='conceito_explicito',
    )
    assert len(calls) == count
    assert output['turns'][0]['trechos'][0]['atos_cmas'] == [first_act]


@pytest.mark.parametrize(('question', 'value', 'before', 'after'), [
    ('A tontura prejudica sua rotina?', 'dizziness', 'ana factors check', 'impact check'),
    ('Faz quanto tempo que isso vem acontecendo?', 'dizziness', 'when check', 'duration check'),
    ('Desde quando sente tontura?', 'dizziness', 'when check', 'since when check'),
    ('Descreva a tontura quando fica de pé.', 'dizziness', 'ana factors check', 'characteristics check'),
    ('Melhorou desde o começo?', 'dizziness', 'ana factors check', 'progression check'),
])
def test_explicit_attribute_uses_the_question_and_retains_model_output(question, value, before, after):
    source = f'Estudante: {question}'
    act = {'slot': 'symptom', 'value': value, 'attributes': [before]}
    rows = anamnese.classify_dialogue(
        anamnese.parse_text_dialogue(source, 'atributo'), segment_model, lambda *args: [act], RUBRIC,
        cmas_context='atributos_explicitos',
    )
    span = rows['turns'][0]['trechos'][0]
    assert span['atos_cmas'] == [dict(act, attributes=[after])]
    assert span['atos_cmas_brutos'] == [act]
    assert source[span['origem']['inicio']:span['origem']['fim']] == question


@pytest.mark.parametrize(('question', 'attributes'), [
    ('O que prejudica sua rotina?', ['ana factors check']),
    ('Piorou desde que tomou o remédio?', ['ana factors check']),
    ('Descreva a duração da tontura.', ['ana factors check']),
    ('Quando começou a tontura?', ['when check']),
    ('Desde quando você sente tontura e onde?', ['when check']),
    ('Desde quando sente tontura?', ['when check', 'frequency check']),
    ('Seu pé fica inchado depois?', ['ana factors check']),
])
def test_explicit_attribute_leaves_ambiguous_or_multiple_requests_intact(question, attributes):
    act = {'slot': 'symptom', 'value': 'dizziness', 'attributes': attributes}
    rows = anamnese.classify_dialogue(
        anamnese.parse_text_dialogue(f'Estudante: {question}', 'atributo'),
        segment_model, lambda *args: [act], RUBRIC, cmas_context='atributos_explicitos',
    )
    assert rows['turns'][0]['atos_cmas'] == [act]
    assert all('atos_cmas_brutos' not in span for span in rows['turns'][0]['trechos'])


@pytest.mark.parametrize(('question', 'attributes', 'remaining'), [
    ('Seu tornozelo fica inchado depois?', ['ana factors check'], []),
    ('Fica inchada depois?', ['ana factors check'], []),
    ('Seu tornozelo fica mais inchado depois?', ['ana factors check'], ['ana factors check']),
    ('Seu tornozelo fica inchado depois de caminhar?', ['ana factors check'], ['ana factors check']),
    ('Caminhar piora o inchaço?', ['ana factors check'], ['ana factors check']),
    ('O que fica inchado depois?', ['ana factors check'], ['ana factors check']),
    ('Seu tornozelo fica inchado depois?', ['location check'], ['location check']),
    ('Seu tornozelo fica inchado depois?', ['ana factors check', 'when check'], ['ana factors check', 'when check']),
])
def test_temporal_swelling_presence_only_removes_the_inferred_factor(question, attributes, remaining):
    source = f'Estudante: {question}'
    act = {'slot': 'symptom', 'value': 'swelling', 'attributes': attributes}
    rows = anamnese.classify_dialogue(
        anamnese.parse_text_dialogue(source, 'presenca'), segment_model, lambda *args: [act], RUBRIC,
        cmas_context='presenca_temporal',
    )
    span = rows['turns'][0]['trechos'][0]
    assert span['atos_cmas'] == [dict(act, attributes=remaining)]
    if attributes != remaining:
        assert span['atos_cmas_brutos'] == [act]
    else:
        assert 'atos_cmas_brutos' not in span
    assert source[span['origem']['inicio']:span['origem']['fim']] == question


def test_cmas_profile_checks_the_selected_checkpoint(tmp_path, monkeypatch):
    import json

    from motor import cmas_profile
    from motor.data import sha256
    from motor.model import MODEL_ID, MODEL_REVISION, TEMPLATE_SHA256

    monkeypatch.setattr(cmas_profile, 'CODE_ROOT', tmp_path)
    type_model = tmp_path / 'tipo.json'
    aliases = tmp_path / 'aliases.json'
    adapter = tmp_path / 'adapter_config.json'
    weights = tmp_path / '0000700_adapters.safetensors'
    for path in (type_model, aliases, adapter, weights):
        path.write_text(path.name)
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps({
        'version': 1, 'status': 'candidato_validacao',
        'model_id': MODEL_ID, 'model_revision': MODEL_REVISION, 'template_sha256': TEMPLATE_SHA256,
        'type_model': {'path': type_model.name, 'sha256': sha256(type_model)},
        'aliases': {'path': aliases.name, 'sha256': sha256(aliases)},
        'systems': {'candidate': {'weights': weights.name, 'context': 'presenca_temporal',
                                  'adapter_hashes': {p.name: sha256(p) for p in (adapter, weights)}}},
    }))
    resolved = cmas_profile.load_profile(path)
    assert (resolved['weights'], resolved['context'], resolved['aliases']) == (weights, 'presenca_temporal', aliases)
    weights.write_text('outro checkpoint')
    with pytest.raises(ValueError, match='Adaptador'):
        cmas_profile.load_profile(path)


@pytest.mark.parametrize(('canonicalize_values', 'use_default'), [(False, False), (True, False), (True, True)])
def test_cli_cmas_profile_opens_exact_weights_and_uses_the_candidate_context(
    tmp_path, capsys, monkeypatch, canonicalize_values, use_default,
):
    import json
    import sys
    from contextlib import contextmanager
    from pathlib import Path

    from motor import cmas_profile, experiment_pt

    source, rubric, alias_path = (tmp_path / name for name in ('entrada.txt', 'roteiro.json', 'aliases.json'))
    source.write_text('Estudante: Seu joelho fica inchado depois?')
    rubric.write_text(json.dumps(RUBRIC))
    alias_path.write_text(json.dumps({'version': 1, 'concepts': [
        {'slot': 'symptom', 'id': 'swelling', 'aliases': ['inchaço']},
    ]}))
    weights = tmp_path / '0000700_adapters.safetensors'
    expected_profile = (
        cmas_profile.CODE_ROOT / 'configs/cmas_candidato_nomes_v4.json' if use_default else Path('perfil.json')
    )

    def load_profile(path):
        assert path == expected_profile
        return {
            'type_model': tmp_path / 'type.json', 'context': 'presenca_temporal', 'aliases': alias_path,
            'weights': weights, 'canonicalize_values': canonicalize_values,
        }

    monkeypatch.setattr(cmas_profile, 'load_profile', load_profile)
    monkeypatch.setattr(anamnese.TurnTypeModel, 'load', lambda path: segment_model)
    monkeypatch.setattr(experiment_pt, 'pinned_model_path', lambda: 'base')

    @contextmanager
    def load(directory, name, base):
        assert (directory, name, base) == (weights.parent, weights.name, 'base')
        yield lambda *args: [{'slot': 'symptom', 'value': 'inchaço', 'attributes': ['ana factors check']}]

    monkeypatch.setattr(experiment_pt, 'candidate_extractor', load)
    args = [] if use_default else ['--cmas-profile', 'perfil.json']
    monkeypatch.setattr(sys, 'argv', ['anamnese', str(source), '--roteiro', str(rubric), *args])
    anamnese.main()
    output = json.loads(capsys.readouterr().out)
    turn = output['turns'][0]
    span = turn['trechos'][0]
    assert span['atos_cmas'] == turn['atos_cmas'] == [
        {'slot': 'symptom', 'value': 'swelling' if canonicalize_values else 'inchaço', 'attributes': []},
    ]
    assert span['atos_cmas_brutos'] == [
        {'slot': 'symptom', 'value': 'inchaço', 'attributes': ['ana factors check']},
    ]


def test_canonicalize_cmas_output_uses_only_declared_slot_specific_equivalences():
    from motor.anamnese import canonicalize_cmas_output

    acts = [
        {'slot': 'habit', 'value': ' Coffee ', 'attributes': []},
        {'slot': 'medication', 'value': ' Coffee ', 'attributes': []},
        {'slot': 'symptom', 'value': '', 'attributes': []},
    ]
    span = {'atos_cmas': acts, 'inicio': 2, 'fim': 10}
    output = {'turns': [{'atos_cmas': acts, 'trechos': [span, {'atos_cmas': None}]}]}
    aliases = {('habit', 'coffee'): 'coffee consumption'}
    result = canonicalize_cmas_output(output, aliases)
    turn = result['turns'][0]
    assert turn['atos_cmas'] == [dict(acts[0], value='coffee consumption'), *acts[1:]]
    assert turn['atos_cmas_brutos'] == acts
    assert turn['trechos'][0] == {
        **span, 'atos_cmas': turn['atos_cmas'], 'atos_cmas_brutos': acts,
    }
    assert turn['trechos'][1] == {'atos_cmas': None}
    assert output['turns'][0]['atos_cmas'] == acts and 'atos_cmas_brutos' not in span


@pytest.mark.parametrize('lead, wording, expected', [
    ('Sobre a tosse.', 'E quanto tempo durou?', 'duration check'),
    ('Sobre a tosse.', 'Quando começou?', 'when check'),
    ('Sobre a tosse e a febre.', 'E quanto tempo durou?', 'when check'),
    ('Sobre a febre.', 'E quanto tempo durou?', 'when check'),
])
def test_explicit_duration_profile_repairs_only_single_grounded_followups(lead, wording, expected):
    dialogue = anamnese.parse_text_dialogue(f'Estudante: {lead} {wording}', 'desenvolvimento')
    act = {'slot': 'symptom', 'value': 'cough', 'attributes': ['when check']}
    aliases = anamnese.load_aliases(anamnese.GROUNDED_ALIASES)

    def extract(text, history):
        return [act] if text.startswith(('E quanto', 'Quando')) else []

    def run(context):
        return anamnese.classify_dialogue(dialogue, segment_model, extract, RUBRIC,
                                          cmas_context=context, cmas_aliases=aliases)['turns'][0]['trechos'][-1]

    old = run(anamnese.PRESENCE_CONTEXT)
    new = run(anamnese.EXPLICIT_DURATION_CONTEXT)
    assert old['atos_cmas'] == [act]
    assert new['atos_cmas'] == [dict(act, attributes=[expected])]
    assert new['origem'] == old['origem']
    if expected == 'duration check':
        assert new['atos_cmas_brutos'] == [act]
