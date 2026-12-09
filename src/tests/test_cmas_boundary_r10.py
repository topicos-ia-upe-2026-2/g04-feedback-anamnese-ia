import json

import pytest

from motor.anamnese import classify_dialogue, segment_limits
from motor.cmas_profile import CLASSIFICATION_BASELINE, inference_options, load_profile
from motor.experiment_pt import adapter_hashes
from motor.patient_segmentation import PatientBoundaryModel, make_patient_resegmenter
from motor.turn_type import TurnTypeModel


def run(turns, classifier, **options):
    dialogue = {'dialogue_id': 'limites', 'turns': turns}
    calls = []
    result = classify_dialogue(
        dialogue, classifier, lambda prompt, history: calls.append((prompt, history)) or [],
        {'id': 'caso', 'itens': [{'id': 'sintoma', 'slot': 'symptom'}]}, **options,
    )
    return result['turns'], calls


def turn(text, speaker='student', identifier='1'):
    return {'id': identifier, 'speaker': speaker, 'text': text}


@pytest.fixture(scope='module')
def classifier():
    return TurnTypeModel.load(CLASSIFICATION_BASELINE.parent / 'tipo_trechos_pt_limiar_028.json')


def test_corresponding_questions_share_character_offsets():
    text = 'A febre voltou? E quanto tempo a dor costuma durar?'
    assert len(segment_limits(turn(text))) == 2
    assert segment_limits(turn(text), boundary_r10=True) == [(0, len(text))]


@pytest.mark.parametrize('tail', [
    'E a recepção já confirmou seu cadastro?',
    'E, mudando de assunto, a dor começou ontem?',
    'E ainda por cima.',
])
def test_separate_topic_and_administrative_requests_keep_boundaries(tail):
    first = 'A febre voltou?'
    text = f'{first} {tail}'
    assert segment_limits(turn(text), boundary_r10=True) == [(0, len(first)), (len(first) + 1, len(text))]


@pytest.mark.parametrize('text', [
    'Desses exames, me diga a data da última mamografia.',
    'Já que você falou do sono, me conta se conseguiu dormir hoje.',
    'Me lembra quando foi seu último exame de urina.',
    'Me diz se tomou ibuprofeno.',
    'Aponta onde na mão você sente dor.',
])
def test_indirect_request_routes_original_wording_and_offsets(classifier, text):
    results, calls = run([turn(text)], classifier, student_scope=True, boundary_r10=True)
    parts = results[0]['trechos']
    assert [(part['inicio'], part['fim'], part['tipo']) for part in parts] == [(0, len(text), 'pergunta')]
    assert calls == [(text, [])]


def test_independent_clause_before_request_keeps_offsets():
    text = 'Arrumei a sala, me diga onde dói.'
    assert segment_limits(turn(text), boundary_r10=True) == [(0, 15), (16, len(text))]


def test_joins_variant_preserves_prefix_without_normalizing_colloquial_requests(classifier):
    prefixed = 'Desses exames, me diga a data da última mamografia.'
    colloquial = 'Me lembra quando foi seu último exame de urina.'
    results, calls = run(
        [turn(prefixed), turn(colloquial, identifier='2')], classifier, boundary_r10_joins=True,
    )
    assert [(part['text'], part['tipo']) for part in results[0]['trechos']] == [(prefixed, 'pergunta')]
    assert [(part['text'], part['tipo']) for part in results[1]['trechos']] == [(colloquial, 'outra_fala')]
    assert calls == [(prefixed, [])]


def test_abstained_clinical_opening_keeps_join_and_recovers_report(classifier):
    text = 'Meu tornozelo foi inchando. Vi a marca da meia.'
    segmenter = make_patient_resegmenter(PatientBoundaryModel({}, 5., .52, {}), {})
    control, _ = run([turn(text, 'patient')], classifier, patient_segmenter=segmenter)
    treated, _ = run([turn(text, 'patient')], classifier, patient_segmenter=segmenter, boundary_r10=True)
    assert [(part['text'], part['tipo']) for part in control[0]['trechos']] == [(text, None)]
    assert [(part['text'], part['tipo']) for part in treated[0]['trechos']] == [(text, 'relato_espontaneo')]


def test_administrative_opening_preserves_type_abstention(classifier):
    text = 'Vim resolver o cadastro. O tornozelo ficou inchado.'
    segmenter = make_patient_resegmenter(PatientBoundaryModel({}, 5., .52, {}), {})
    results, _ = run([turn(text, 'patient')], classifier, patient_segmenter=segmenter, boundary_r10=True)
    assert [(part['text'], part['tipo']) for part in results[0]['trechos']] == [(text, None)]


def test_patient_variant_recovers_opening_without_touching_student_routing(classifier):
    opening = 'Meu tornozelo foi inchando. Vi a marca da meia.'
    request = 'A febre voltou? E quanto tempo a dor costuma durar?'
    segmenter = make_patient_resegmenter(PatientBoundaryModel({}, 5., .52, {}), {})
    dialogue = [turn(opening, 'patient'), turn(request, identifier='2')]
    control, control_calls = run(dialogue, classifier, patient_segmenter=segmenter)
    revised, calls = run(dialogue, classifier, patient_segmenter=segmenter, boundary_r10_patient=True)
    assert revised[0]['trechos'][0]['tipo'] == 'relato_espontaneo'
    assert len(control[1]['trechos']) == 2
    assert revised[1] == control[1]
    assert calls == control_calls


def test_oracle_overrides_limits_and_keeps_type_classification(classifier):
    request = 'A febre voltou? E quanto tempo a dor costuma durar?'
    patient = 'Sim. Não medimos a temperatura.'

    def oracle(current, initial_limits):
        if current['speaker'] == 'student':
            assert initial_limits == [(0, len(request))]
            return [(0, 15), (16, len(request))]
        return [(0, len(patient))]

    def patient_segmenter(*args, **kwargs):
        pytest.fail('a substituição precisa manter os limites do paciente')

    results, calls = run(
        [turn(request), turn(patient, 'patient', '2')], classifier,
        boundary_r10=True, boundary_override=oracle, patient_segmenter=patient_segmenter,
    )
    assert [part['text'] for part in results[0]['trechos']] == ['A febre voltou?', 'E quanto tempo a dor costuma durar?']
    assert all(part['tipo'] == 'pergunta' for part in results[0]['trechos'])
    assert [(part['inicio'], part['fim']) for part in results[1]['trechos']] == [(0, len(patient))]
    assert [text for text, _ in calls] == ['A febre voltou?', 'E quanto tempo a dor costuma durar?']


def test_profile_flag_is_optional_and_must_be_boolean(tmp_path):
    source = json.loads(CLASSIFICATION_BASELINE.read_text())
    spec = source['systems']['candidate']
    weights = tmp_path / 'adapters.safetensors'
    weights.write_bytes(b'weights')
    (tmp_path / 'adapter_config.json').write_text('{}')
    spec.update(weights=str(weights), adapter_hashes=adapter_hashes(tmp_path, weights.name))
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps(source))
    assert 'boundary_r10' not in inference_options(load_profile(path), {})

    spec.update(boundary_r10=True, boundary_r10_joins=True, boundary_r10_patient=True)
    path.write_text(json.dumps(source))
    assert inference_options(load_profile(path), {})['boundary_r10'] is True
    assert inference_options(load_profile(path), {})['boundary_r10_joins'] is True
    assert inference_options(load_profile(path), {})['boundary_r10_patient'] is True

    spec['boundary_r10'] = 'true'
    path.write_text(json.dumps(source))
    with pytest.raises(TypeError, match='boundary_r10'):
        load_profile(path)
