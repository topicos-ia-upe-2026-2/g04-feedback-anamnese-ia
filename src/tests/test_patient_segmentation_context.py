from motor.patient_segmentation import PatientBoundaryModel
from motor.patient_segmentation_context import (
    MarkedBoundaryModel,
    recover_opening_report,
)


def test_explicit_topic_change_blocks_join_even_when_model_accepts_it():
    first = 'Não tomei.'
    second = 'Aliás, meu tornozelo anda doendo.'
    text = f'{first} {second}'
    spans = [(0,len(first)), (len(first)+1,len(text))]
    model = MarkedBoundaryModel({'context:question': 0.0}, 5., .52, {})
    baseline = PatientBoundaryModel(model.weights,model.intercept,model.threshold,{})
    assert baseline.segment(text, spans, 'Usou remédio?', Classifier(), []) == [(0,len(text))]
    assert model.segment(text, spans, 'Usou remédio?', Classifier(), []) == spans


class Classifier:
    def predict_with_score(self, *_):
        return 'resposta', .36


def test_recovers_an_abstained_opening_narrative_when_there_is_no_prior_speech():
    parts = [{}, {}]
    span = {'text':'Senti uma pontada na panturrilha. Voltei andando devagar.',
            'tipo':None,'motivos':['baixa_confianca_tipo'],'status_tipo':'inconclusivo'}
    merged = [span]
    result = recover_opening_report(parts, merged, [], [])
    assert result[0]['tipo']=='relato_espontaneo'
    assert result[0]['motivos']==[] and result[0]['status_tipo']=='ok'
    assert span['tipo'] is None


def test_keeps_abstention_for_procedures_incomplete_evidence_or_previous_question():
    parts = [{}, {}]
    administrative = {'text':'Notei que o cadastro não foi localizado. Vou buscar o cartão.',
                      'tipo':None,'motivos':['baixa_confianca_tipo'],'status_tipo':'inconclusivo'}
    unavailable = dict(administrative,text='Senti dor no pé. [inaudível].',motivos=['fala_inaudivel'])
    reply = dict(administrative,text='Senti dor no pé. Foi ontem.')
    assert recover_opening_report(parts,[administrative],[],[]) == [administrative]
    assert recover_opening_report(parts,[unavailable],[],[]) == [unavailable]
    assert recover_opening_report(parts,[reply],[{'speaker':'student','text':'Quando doeu?'}],[]) == [reply]


def test_opening_observation_requires_clinical_content():
    text = 'Notei que a janela estava aberta. Depois fechei a porta.'
    span = {'text':text,'tipo':None,'motivos':['baixa_confianca_tipo'],'status_tipo':'inconclusivo'}
    assert recover_opening_report([{}, {}], [span], [], []) == [span]
