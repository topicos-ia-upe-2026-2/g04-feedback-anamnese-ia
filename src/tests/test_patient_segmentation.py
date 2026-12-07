import pytest

from motor.patient_segmentation import apply_boundary_decisions, eligible_boundary
from motor.segments import split_segments


def test_preserve_offsets_when_joining_an_elliptical_answer():
    text = '  Na terça.   Logo depois do intervalo.  '
    spans = split_segments(text)
    joined = apply_boundary_decisions(text, spans, [True])
    assert joined == [(2, len(text.rstrip()))]
    assert text[slice(*joined[0])] == 'Na terça.   Logo depois do intervalo.'
    assert apply_boundary_decisions(text, spans, [False]) == spans


@pytest.mark.parametrize('text', [
    'Na terça. Pode esperar um instante?',
    'Na terça. [inaudível].',
    'Na terça. [interrompida].',
])
def test_protected_patient_boundary_is_never_joined(text):
    spans = split_segments(text)
    assert not eligible_boundary(text, *spans)
    assert apply_boundary_decisions(text, spans, [True]) == spans


def test_join_decisions_require_one_value_per_boundary():
    text = 'Sim. Só um pouco.'
    with pytest.raises(ValueError, match='limites'):
        apply_boundary_decisions(text, split_segments(text), [])


def test_boundary_artifact_roundtrips_and_keeps_the_cutoff(tmp_path):
    from motor.patient_segmentation import PatientBoundaryModel, fit

    model = fit([{'match': 0}, {'match': 0}, {'match': 1}, {'match': 1}],
                [False, False, True, True], [1, 1, 1, 1], threshold=.68,
                provenance={'phase': 'desenvolvimento'})
    path = tmp_path / 'weights.json'
    model.save(path)
    restored = PatientBoundaryModel.load(path)
    assert restored.threshold == .68
    assert restored.provenance['phase'] == 'desenvolvimento'
    assert restored.probability({'match': 0}) < .50 < restored.probability({'match': 1})


def test_inference_callback_joins_only_patient_and_rebuilds_original_evidence():
    from motor.anamnese import classify_dialogue, parse_text_dialogue
    from motor.patient_segmentation import make_patient_resegmenter

    class Merge:
        def segment(self, text, spans, student, classifier, vocabulary):
            assert student == 'Quando aconteceu?'
            return [(spans[0][0], spans[-1][1])]

    def speech_type(text, speaker, history):
        return 'pergunta' if speaker == 'student' else 'resposta'

    speech_type.unit = 'segment'
    transcript = 'Estudante: Quando aconteceu?\nPaciente: Na terça. Logo após a pausa.'
    original = parse_text_dialogue(transcript, 'synthetic')
    profile = {'id': 'synthetic', 'itens': [{'id': 'symptom', 'slot': 'symptom'}]}
    student, patient = classify_dialogue(original, speech_type, lambda *_: [], profile)['turns']
    turn = original['turns'][1]
    resegment = make_patient_resegmenter(Merge(), {})
    unchanged = resegment(original['turns'][0], student['trechos'], [], speech_type)
    assert unchanged == student['trechos']
    merged, = resegment(turn, patient['trechos'], original['turns'][:1], speech_type)
    start, end = merged['origem']['inicio'], merged['origem']['fim']
    assert merged['text'] == transcript[start:end] == turn['text']
    assert merged['tipo'] == 'resposta'
    assert merged['encaminhado_cmas'] is False


def test_callback_prefers_exact_primitive_history():
    from motor.anamnese import classify_dialogue, parse_text_dialogue
    from motor.patient_segmentation import make_patient_resegmenter

    class Merge:
        def segment(self, text, spans, student, classifier, vocabulary):
            return [(spans[0][0], spans[-1][1])]

    def speech_type(text, speaker, history):
        if speaker == 'student':
            return 'pergunta'
        if text == 'Na terça. Logo após a pausa.':
            assert history == [{'speaker': 'student', 'text': 'Qual foi o momento?'}]
        return 'resposta'

    speech_type.unit = 'segment'
    original = parse_text_dialogue('Estudante: Pode sentar. Quando aconteceu?\nPaciente: Na terça. Logo após a pausa.', 'test')
    rubric = {'id': 'synthetic', 'itens': [{'id': 'symptom', 'slot': 'symptom'}]}
    patient = classify_dialogue(original, speech_type, lambda *_: [], rubric)['turns'][1]
    callback = make_patient_resegmenter(Merge(), {})
    [joined] = callback(original['turns'][1], patient['trechos'], original['turns'][:1], speech_type,
                        primitive_history=[{'speaker': 'student', 'text': 'Qual foi o momento?'}])
    assert joined['tipo'] == 'resposta'
