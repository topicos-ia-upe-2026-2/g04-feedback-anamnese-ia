from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from motor import pilot_pt
from motor.cmas_profile import CLASSIFICATION_BASELINE
from motor.data import sha256
from motor.experiment_pt import adapter_hashes
from motor.model import MODEL_ID, MODEL_REVISION, TEMPLATE_SHA256
from motor.pilot_pt import CONFIG, read_json, review_packet, save_json
from motor.prepare_pt import save_jsonl


def sample_dialogue(name):
    text = f'Você sentiu falta de ar em {name}?'
    acts = [{'slot': 'symptom', 'value': 'shortness of breath', 'attributes': []}]
    turn = {'id': '1', 'text': text, 'source_role': 'student', 'speaker': 'student',
            'trechos': [{'inicio': 0, 'fim': len(text), 'tipo': 'pergunta', 'acts': acts}]}
    return {'dialogue_id': name, 'contrast_group': name, 'turns': [turn]}


def profile_file(path, file_prefix):
    base = read_json(CLASSIFICATION_BASELINE)
    systems = {}
    for name in ('candidate', 'lora04'):
        folder = path.parent / (file_prefix if name == 'candidate' else name)
        folder.mkdir(exist_ok=True)
        weights = folder / 'adapters.safetensors'
        weights.write_text(file_prefix if name == 'candidate' else name)
        (folder / 'adapter_config.json').write_text('{}')
        systems[name] = {'weights': str(weights), 'context': 'duas_falas',
                         'adapter_hashes': adapter_hashes(folder, weights.name)}
    save_json(path, {'version': 1, 'status': 'candidato_validacao', 'model_id': MODEL_ID,
                     'model_revision': MODEL_REVISION, 'template_sha256': TEMPLATE_SHA256,
                     'type_model': base['type_model'], 'aliases': base['aliases'], 'systems': systems,
                     'canonicalize_values': True})
    return path


def test_profile_workflow_preserves_cli_normalization_and_independence(tmp_path, monkeypatch):
    from motor import pilot_profiles

    args = SimpleNamespace(
        candidate_profile=profile_file(tmp_path / 'candidate.json', 'step1000'),
        baseline_profile=profile_file(tmp_path / 'baseline.json', 'step700'),
        validation=tmp_path / 'valid.jsonl', config=CONFIG, validation_report=tmp_path / 'validation.json',
        packet=tmp_path / 'packet.json', first=tmp_path / 'a.json', second=tmp_path / 'b.json',
        reconciled=tmp_path / 'review.json', alias_review=tmp_path / 'alias-review.json',
        output=tmp_path / 'frozen', frozen=tmp_path / 'frozen',
    )
    save_jsonl(args.validation, [sample_dialogue('Manaus')])
    test = [sample_dialogue('Recife')]
    save_json(args.packet, review_packet(test))
    common = {'human': True, 'blind': True, 'source_sha256': sha256(args.packet), 'dialogues': test}
    save_json(args.first, dict(common, reviewer_id='A'))
    save_json(args.second, dict(common, reviewer_id='B'))
    save_json(args.reconciled, dict(common, reviewer_id='C', blind=False, resolutions={},
                                  review_sha256={'first': sha256(args.first), 'second': sha256(args.second)}))
    save_json(args.alias_review, {'reviewed': True, 'reviewer_id': 'D',
                                 'aliases_sha256': read_json(args.candidate_profile)['aliases']['sha256']})
    monkeypatch.setattr(pilot_pt, 'MIN_DIALOGUES', 1)
    monkeypatch.setattr(pilot_pt, 'MIN_QUESTIONS', 1)
    monkeypatch.setattr(pilot_pt, 'EVALUATED_TESTS', tmp_path / 'registry')
    monkeypatch.setattr(pilot_profiles, 'pinned_model_path', lambda: 'fake')

    @contextmanager
    def fake_extractor(directory, name, model_path):
        assert model_path == 'fake'
        yield lambda text, history: [{'slot': 'symptom', 'value': 'dyspnea', 'attributes': []}]

    monkeypatch.setattr(pilot_profiles, 'candidate_extractor', fake_extractor)
    report = pilot_profiles.validate_profiles(args)
    assert set(report['systems']) == {'candidato', 'bilingue_700', 'lora04'}
    assert report['systems']['candidato']['metrics']['cmas']['exact']['slot_value_micro']['f1'] == 1
    save_json(args.validation_report, report)

    independent = read_json(args.first)
    save_json(args.first, dict(independent, human=False, blind=False, assistance='ai'))
    with pytest.raises(ValueError, match='declaração de independência'):
        pilot_profiles.freeze_profiles(args)
    save_json(args.first, dict(independent, assistance='ai'))
    with pytest.raises(ValueError, match='declaração de independência'):
        pilot_profiles.freeze_profiles(args)
    save_json(args.first, independent)
    from motor.cmas_profile import load_profile
    from motor.segment_type import segment_groups

    assets = load_profile(args.candidate_profile)
    with pytest.raises(ValueError, match='Diálogo repetido'):
        pilot_pt.freeze_annotations(
            args, report, report['protocol'], (assets['type_model'],), assets['aliases'],
            additional_training_groups=(segment_groups(test),),
        )
    pilot_profiles.freeze_profiles(args)
    profile = read_json(args.candidate_profile)
    save_json(args.candidate_profile, dict(profile, canonicalize_values=False))
    with pytest.raises(ValueError, match='perfil|normalização'):
        pilot_profiles.evaluate_profiles(args)
    save_json(args.candidate_profile, profile)
    pilot_profiles.evaluate_profiles(args)
    result = read_json(args.frozen / 'results.json')
    assert result['systems']['candidato']['metrics']['cmas']['exact']['slot_value_micro']['f1'] == 1
    assert result['paired_bootstrap']['bilingue_700']['concept_f1']['delta'] == 0
    assert result['promotion']['eligible'] is False
    assert report['promotion']['eligible'] is False
    assert result['systems']['candidato']['decision'] == 'revisao_assistida'
    with pytest.raises(ValueError, match='já foi registrada'):
        pilot_profiles.evaluate_profiles(args)


def test_paired_bootstrap_reports_differences_for_the_same_dialogues():
    from motor.pilot_profiles import paired_bootstrap

    perfect = [(1, 0, 0), (3, 0, 0)]
    missed = [(0, 0, 1), (0, 0, 3)]
    counts = {'candidato': {'concept_f1': perfect, 'attribute_f1': perfect},
              'control': {'concept_f1': missed, 'attribute_f1': missed}}
    result = paired_bootstrap(counts, draws=80)
    assert result['control']['concept_f1'] == {'delta': 1, 'intervalo_95': [1, 1]}


def test_evaluation_registry_identifies_transcripts_across_order_and_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot_pt, 'EVALUATED_TESTS', tmp_path / 'registry')
    first, second = sample_dialogue('Manaus'), sample_dialogue('Recife')
    renamed = dict(first, dialogue_id='outro-id', contrast_group='outro-grupo',
                   turns=[dict(first['turns'][0], id='outra-fala')])
    with pilot_pt.evaluation_slot([first, second], tmp_path / 'result.json') as registry:
        save_json(registry, {'ok': True})
    with pytest.raises(ValueError, match='já foi registrada'), pilot_pt.evaluation_slot(
        [second, renamed], tmp_path / 'other-result.json',
    ):
        pytest.fail('Uma transcrição já avaliada foi aceita após renomear os IDs')


def test_agreement_keeps_falantes_boundaries_types_and_acts_separate():
    first = [sample_dialogue('Manaus')]
    second = [sample_dialogue('Manaus')]
    span = second[0]['turns'][0]['trechos'][0]
    span['acts'] = [dict(span['acts'][0], attributes=['when check'])]
    agreement = pilot_pt.review_agreement(first, second)
    assert agreement['speaker'] == {'matched': 1, 'total': 1}
    assert agreement['boundaries']['f1'] == 1
    assert agreement['types_on_matched_boundaries'] == {'matched': 1, 'total': 1}
    assert agreement['cmas']['slot_value_micro']['f1'] == 1
    assert agreement['cmas']['attribute_micro']['fp'] == 1


@pytest.mark.parametrize(('gain', 'lower', 'concept_delta', 'gate_fp', 'clinical_fp', 'passed'), [
    (.85 - .80, .01, .0, 0, 0, True),
    (.049, .02, .0, 0, 0, False),
    (.06, .0, .0, 0, 0, False),
    (.06, .01, -.011, 0, 0, False),
    (.06, .01, .0, 1, 0, False),
    (.06, .01, .0, 0, 1, False),
])
def test_promotion_requires_practical_and_statistical_gain(gain, lower, concept_delta, gate_fp, clinical_fp, passed):
    from motor.pilot_profiles import promotion_report

    def system(gate, clinical):
        return {'criteria': {'coverage': {'passed': True}}, 'metrics': {'gate': {'fp': gate},
                'diagnostics': {'unexpected_clinical_outputs': clinical}}}

    systems = {'candidato': system(gate_fp, clinical_fp), 'bilingue_700': system(0, 0)}
    bootstrap = {'bilingue_700': {'attribute_f1': {'delta': gain, 'intervalo_95': [lower, .12]},
                                 'concept_f1': {'delta': concept_delta, 'intervalo_95': [-.01, .02]}}}
    assert promotion_report(systems, bootstrap, final=True)['eligible'] is passed
    assert promotion_report(systems, bootstrap, final=False)['eligible'] is False


def test_diagnostics_distinguish_routing_misses_from_attribute_errors():
    from motor.pilot_profiles import extraction_diagnostics

    act = {'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']}
    expected = {'acts': [act], 'tipo': 'pergunta'}
    wrong = {'encaminhado_cmas': True, 'atos_cmas': [dict(act, attributes=['when check'])]}
    rows = [
        (None, expected, wrong, {}),
        (None, expected, {}, {}),
        (None, {'acts': []}, wrong, {}),
    ]
    report = extraction_diagnostics(rows)
    assert report['missed_gold_questions'] == 1
    assert report['unexpected_clinical_outputs'] == 1
    assert report['attribute_counts']['duration check']['fn'] == 2
    assert report['attribute_counts']['when check']['fp'] == 2
    assert report['aligned_extraction']['n'] == 2
    assert report['aligned_extraction']['attribute_micro']['fn'] == 1


def test_diagnostics_distinguish_attribute_label_from_concept_name():
    from motor.pilot_profiles import extraction_diagnostics

    gold = {'slot': 'symptom', 'value': 'chest tightness', 'attributes': ['duration check']}
    actual = {'encaminhado_cmas': True, 'atos_cmas': [dict(gold, value='chest discomfort')]}
    result = extraction_diagnostics([(None, {'acts': [gold]}, actual, {})], aliases={})
    assert result['aligned_extraction']['attribute_micro']['f1'] == 0
    assert result['aligned_attribute_labels']['f1'] == 1
    assert result['v4_gold_coverage']['supported'] == 0
    assert result['v4_gold_coverage']['total'] == 1


def test_duration_ablation_rejects_switching_weights(tmp_path):
    from motor import pilot_profiles
    from motor.anamnese import EXPLICIT_DURATION_CONTEXT, PRESENCE_CONTEXT

    candidate = profile_file(tmp_path / 'candidate.json', 'step1000')
    ablation = profile_file(tmp_path / 'ablation.json', 'step750')
    baseline = profile_file(tmp_path / 'baseline.json', 'step700')
    for path, mode in ((candidate, EXPLICIT_DURATION_CONTEXT), (ablation, PRESENCE_CONTEXT)):
        profile = read_json(path)
        profile['systems']['candidate']['context'] = mode
        save_json(path, profile)
    validation = tmp_path / 'valid.jsonl'
    save_jsonl(validation, [sample_dialogue('Goiânia')])
    args = SimpleNamespace(candidate_profile=candidate, ablation_profile=ablation, baseline_profile=baseline,
                           validation=validation, config=CONFIG)
    with pytest.raises(ValueError, match='conservar o adaptador'):
        pilot_profiles.validate_profiles(args)


def test_concept_terminology_is_hash_checked_and_does_not_change_shared_scoring(tmp_path):
    from motor.cmas_profile import load_profile
    from motor.pilot_profiles import resolve_comparison

    candidate = profile_file(tmp_path / 'candidate.json', 'step1250')
    baseline = profile_file(tmp_path / 'baseline.json', 'step700')
    path = tmp_path / 'terminology.json'
    save_json(path, {'version': 1, 'concepts': [{'slot':'symptom','id':'wrist pain','aliases':['dor no pulso']}]})
    data = read_json(candidate)
    data['systems']['candidate']['terminology'] = {'path': str(path), 'sha256': sha256(path)}
    data['systems']['candidate']['patient_context'] = True
    save_json(candidate, data)
    args = SimpleNamespace(candidate_profile=candidate, baseline_profile=baseline, config=CONFIG)
    systems, shared, selection, protocol = resolve_comparison(args)
    assert shared['terminology'] == path and shared['patient_context'] is True
    assert selection['candidato']['terminology_sha256'] == sha256(path)
    assert selection['candidato']['patient_context'] is True
    assert 'terminology_sha256' not in selection['bilingue_700']
    assert systems['bilingue_700']['aliases'] == shared['aliases']
    assert protocol['aliases_sha256'] != sha256(path)
    assert 'cmas_concept_grounding.py' in protocol['source_sha256']
    path.write_text('{}')
    with pytest.raises(ValueError, match='terminologia'):
        load_profile(candidate)


def test_profile_records_patient_boundary_model_sha(tmp_path):
    from motor.cmas_profile import load_profile
    from motor.pilot_profiles import resolve_comparison

    candidate = profile_file(tmp_path / 'candidate.json', 'step300_r4')
    baseline = profile_file(tmp_path / 'baseline.json', 'step700')
    model = tmp_path / 'patient-boundary.json'
    model.write_text('{}')
    digest = sha256(model)
    data = read_json(candidate)
    data['systems']['candidate']['patient_boundary_model'] = {'path': str(model), 'sha256': digest}
    save_json(candidate, data)
    args = SimpleNamespace(candidate_profile=candidate, baseline_profile=baseline, config=CONFIG)
    _, shared, selection, _ = resolve_comparison(args)
    assert shared['patient_boundary_model'] == model
    assert selection['candidato']['patient_boundary_model_sha256'] == digest
    assert 'patient_boundary_model_sha256' not in selection['bilingue_700']
    model.write_text('{"replaced":true}')
    with pytest.raises(ValueError, match='segmentação'):
        load_profile(candidate)
