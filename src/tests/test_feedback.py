import json
from pathlib import Path

import pytest

from motor import anamnese, feedback

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def session():
    roteiro = json.loads((ROOT / 'examples/roteiro_respiratorio.json').read_text())
    rubrica = json.loads((ROOT / 'configs/rubrica_feedback_respiratorio_v1.json').read_text())
    dialogue = json.loads((ROOT / 'examples/anamnese_revisada.json').read_text())

    def label(text, speaker, history):
        return 'pergunta' if speaker == 'student' and text.endswith('?') else 'outra_fala'

    label.unit = 'segment'

    def extract(text, history):
        if text == 'Quando a tosse começou?':
            return [{'slot': 'symptom', 'value': 'cough', 'attributes': ['when check']}]
        if 'medicamento' in text:
            return [{'slot': 'medication', 'value': 'medication', 'attributes': []}]
        return []

    return anamnese.classify_dialogue(dialogue, label, extract, roteiro), roteiro, rubrica


def answer(pack):
    return {
        item['id']: {
            'decisao': 'ausente', 'falas': [],
            'justificativa': 'O comportamento não foi observado.',
        }
        for item in pack['criterios']
    }


def observe(row, *ids):
    row.update(decisao='adequado', falas=list(ids),
               justificativa='Reconheceu ou investigou o tema.')


def test_recovers_question_missed_by_cmas(session):
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    observe(findings['hda_duracao'], '5')
    result = feedback.evaluate(pack, lambda _: json.dumps(findings))
    item = result['avaliacao']['hda_duracao']
    assert item['estado'] == 'abordado'
    assert item['evidencias'][0]['text'] == 'E a tosse já dura quantos dias?'
    assert next(row for row in result['resumo_roteiro']
                if row['id'] == 'queixa_principal_tosse')['status'] == 'parcial'
    assert 'escopo_revisado' not in item


def test_text_control_excludes_all_cmas_fields(session):
    messages = feedback.messages_for(feedback.build_pack(*session), 'texto')
    payload = json.loads(messages[-1]['content'])
    assert 'resumo_roteiro' not in payload
    assert payload['falas'][4] == {
        'id': '5', 'speaker': 'student', 'text': 'E a tosse já dura quantos dias?',
        'qualidade_incompleta': False,
    }


@pytest.mark.parametrize('ids', [('6',), ('imaginaria',)])
def test_rejects_patient_only_or_unknown_as_student_evidence(session, ids):
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    observe(findings['hda_inicio'], '3')
    observe(findings['hda_duracao'], *ids)
    result = feedback.evaluate(pack, lambda _: json.dumps(findings), verify=review_reply(findings))
    assert result['status'] == 'preliminar_com_revisao'
    assert result['criterios_em_revisao'] == ['hda_duracao']
    assert result['avaliacao']['hda_duracao']['estado'] == 'inconclusivo'
    assert not result['avaliacao']['hda_duracao']['evidencias']
    assert result['resumo_roteiro']


def test_incomplete_transcript_preserves_observed_and_withholds_absences(session):
    pack = feedback.build_pack(*session, completa=False)
    findings = answer(pack)
    observe(findings['hda_duracao'], '5')
    result = feedback.evaluate(pack, lambda _: json.dumps(findings))
    assert result['avaliacao']['hda_duracao']['nivel'] == 2
    assert result['avaliacao']['encerramento']['estado'] == 'inconclusivo'
    assert result['avaliacao']['encerramento']['nivel'] is None
    assert not result['feedback_formativo']['acoes_de_melhoria']


def test_complete_absence_records_review_scope_and_uses_rubric_suggestions(session):
    pack = feedback.build_pack(*session)
    result = feedback.evaluate(pack, lambda _: json.dumps(answer(pack)), verify=review_reply(answer(pack)))
    assert result['avaliacao']['encerramento']['escopo_revisado']['ate_fala_id'] == '9'
    actions = result['feedback_formativo']['acoes_de_melhoria']
    assert len(actions) == 3
    assert actions[0]['prioridade'] == 'critica'
    assert actions[0]['criterio_id'] == 'alergias'


def test_rejects_wrong_case_and_mismatched_segment_text(session):
    classification, roteiro, rubrica = session
    with pytest.raises(ValueError, match='roteiro'):
        feedback.build_pack(classification, dict(roteiro, id='outro'), rubrica)
    classification['turns'][2]['trechos'][0]['text'] = 'Pergunta diferente'
    with pytest.raises(ValueError, match='intervalo'):
        feedback.build_pack(*session)


def test_invalid_generation_returns_only_existing_coverage(session):
    result = feedback.evaluate(feedback.build_pack(*session), lambda _: '```json')
    assert result['status'] == 'revisao_necessaria'
    assert result['avaliacao'] == {}
    assert len(result['resumo_roteiro']) == 7


def test_inaudible_turn_withholds_omissions_but_extraction_failure_does_not(session):
    classification, _, _ = session
    classification['turns'][4]['motivos'] = ['falha_extrator_cmas']
    pack = feedback.build_pack(*session)
    result = feedback.evaluate(pack, lambda _: json.dumps(answer(pack)), verify=review_reply(answer(pack)))
    assert result['avaliacao']['encerramento']['estado'] == 'ausente'
    classification['turns'][8]['motivos'] = ['fala_inaudivel']
    pack = feedback.build_pack(*session)
    result = feedback.evaluate(pack, lambda _: json.dumps(answer(pack)), verify=review_reply(answer(pack)))
    assert result['avaliacao']['encerramento']['estado'] == 'inconclusivo'


def test_preserves_attribute_link_and_administrative_question(session):
    pack = feedback.build_pack(*session)
    assert pack['falas'][2]['trechos'][0]['atos_cmas'] == [
        {'slot': 'symptom', 'value': 'cough', 'attributes': ['when check']},
    ]
    patient = pack['falas'][5]
    assert [span['text'] for span in patient['trechos']] == ['Quatro dias.', 'Posso beber água?']
    assert all(span['atos_cmas'] is None for span in patient['trechos'])


def test_late_noise_preserves_assessment_of_complete_opening(session):
    classification, _, _ = session
    classification['turns'][8]['motivos'] = ['fala_inaudivel']
    pack = feedback.build_pack(*session)
    result = feedback.evaluate(pack, lambda _: json.dumps(answer(pack)), verify=review_reply(answer(pack)))
    assert result['avaliacao']['abertura']['estado'] == 'ausente'
    assert result['avaliacao']['encerramento']['estado'] == 'inconclusivo'


def review_reply(findings):
    def generate(messages):
        payload = json.loads(messages[-1]['content'])
        assert 'resumo_roteiro' not in payload
        assert all('atos_cmas' not in turn and 'trechos' not in turn for turn in payload['falas'])
        return json.dumps({item['id']: findings[item['id']] for item in payload['criterios']})
    return generate


def test_checks_the_transcript_before_accepting_an_omission(session):
    pack = feedback.build_pack(*session)
    first = answer(pack)
    checked = answer(pack)
    observe(checked['hda_duracao'], '5')
    observe(checked['medicamentos'], '7')

    result = feedback.evaluate(pack, lambda _: json.dumps(first), verify=review_reply(checked))

    for criterion, ref in [('hda_duracao', '5'), ('medicamentos', '7')]:
        assert result['avaliacao'][criterion]['estado'] == 'abordado'
        assert [line['id'] for line in result['avaliacao'][criterion]['evidencias']] == [ref]
        assert criterion not in [action['criterio_id'] for action in result['feedback_formativo']['acoes_de_melhoria']]
    assert result['avaliacao']['alergias']['estado'] == 'ausente'


def test_fails_closed_when_omission_review_unavailable(session):
    pack = feedback.build_pack(*session)

    def broken(messages):
        raise RuntimeError('Falha da segunda leitura')

    result = feedback.evaluate(pack, lambda _: json.dumps(answer(pack)), verify=broken)

    assert result['avaliacao']['alergias']['estado'] == 'inconclusivo'
    assert 'alergias' in result['criterios_em_revisao']
    assert result['feedback_formativo']['acoes_de_melhoria'] == []


def test_distinguishes_duration_from_onset_even_when_both_passes_confuse_them(session):
    pack = feedback.build_pack(*session)
    first = answer(pack)
    checked = answer(pack)
    observe(first['hda_inicio'], '5')
    observe(checked['hda_inicio'], '5')
    observe(checked['hda_duracao'], '5')

    result = feedback.evaluate(pack, lambda _: json.dumps(first), verify=review_reply(checked))

    assert result['avaliacao']['hda_duracao']['estado'] == 'abordado'
    assert result['avaliacao']['hda_inicio']['estado'] == 'inconclusivo'
    assert 'hda_inicio' in result['criterios_em_revisao']


def test_allergy_question_counts_despite_cmas_schema_failure(session):
    classification, _, _ = session
    turn = classification['turns'][6]
    turn['text'] = 'Você teve alergia a algum remédio?'
    turn['trechos'] = []
    turn['atos_cmas'] = None
    turn['motivos'] = ['esquema_cmas_invalido']
    med = next(row for row in classification['resumo_roteiro'] if row['id'] == 'medicamentos')
    med.update(status='inconclusivo', evidencias=[], evidencias_trechos=[], atributos_identificados=[])
    pack = feedback.build_pack(*session)
    first = answer(pack)
    first['alergias'].update(decisao='inconclusivo', falas=['7'])
    checked = answer(pack)
    observe(checked['alergias'], '7')

    result = feedback.evaluate(pack, lambda _: json.dumps(first), verify=review_reply(checked))

    assert result['avaliacao']['alergias']['estado'] == 'abordado'
    assert result['avaliacao']['alergias']['evidencias'][0]['text'] == turn['text']


def test_treats_time_before_the_symptom_started_as_onset(session):
    classification, _, _ = session
    turn = classification['turns'][2]
    turn['text'] = 'Quanto tempo depois da faxina a tosse começou?'
    turn['trechos'] = []
    summary = next(row for row in classification['resumo_roteiro'] if row['id'] == 'queixa_principal_tosse')
    summary['evidencias_trechos'] = []
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    observe(findings['hda_inicio'], '3')

    result = feedback.evaluate(pack, lambda _: json.dumps(findings), verify=review_reply(findings))

    assert result['avaliacao']['hda_inicio']['estado'] == 'abordado'
    assert result['avaliacao']['hda_inicio']['evidencias'][0]['id'] == '3'


def test_generic_opening_does_not_support_temporal_credit(session):
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    observe(findings['hda_inicio'], '1')

    result = feedback.evaluate(pack, lambda _: json.dumps(findings), verify=review_reply(findings))

    assert result['avaliacao']['hda_inicio']['estado'] == 'inconclusivo'
    assert 'hda_inicio' in result['criterios_em_revisao']


def test_explicit_temporal_question_blocks_an_omission_even_if_both_readings_miss_it(session):
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    result = feedback.evaluate(pack, lambda _: json.dumps(findings), verify=review_reply(findings))

    assert result['avaliacao']['hda_inicio']['estado'] == 'inconclusivo'
    assert [row['id'] for row in result['avaliacao']['hda_inicio']['evidencias']] == ['3']
    assert 'hda_inicio' in result['criterios_em_revisao']


def test_critical_positive_cannot_cite_a_question_about_medications_only(session):
    pack = feedback.build_pack(*session)
    first = answer(pack)
    observe(first['alergias'], '7')
    checked = answer(pack)

    result = feedback.evaluate(pack, lambda _: json.dumps(first), verify=review_reply(checked))

    assert result['avaliacao']['alergias']['estado'] == 'ausente'


@pytest.mark.parametrize(('text', 'criterion', 'expected'), [
    ('E a tosse? Desde quando você está com febre?', 'hda_inicio', 'inconclusivo'),
    ('Faz um mês que está com tosse?', 'hda_duracao', 'abordado'),
    ('Já são três dias de tosse?', 'hda_duracao', 'abordado'),
    ('Você tem alergia alimentar?', 'alergias', 'inconclusivo'),
])
def test_review_checks_the_subject_of_the_cited_question(session, text, criterion, expected):
    classification, _, _ = session
    turn = classification['turns'][2]
    turn.update(text=text, trechos=[], atos_cmas=[])
    item = next(row for row in classification['resumo_roteiro'] if row['id'] == 'queixa_principal_tosse')
    item['evidencias_trechos'] = []
    pack = feedback.build_pack(*session)
    findings = answer(pack)
    observe(findings[criterion], '3')

    result = feedback.evaluate(pack, lambda _: json.dumps(findings), verify=review_reply(findings))

    assert result['avaliacao'][criterion]['estado'] == expected


def test_preserves_adequate_temporal_rating_when_review_confirms_same_evidence(session):
    pack = feedback.build_pack(*session)
    first = answer(pack)
    observe(first['hda_duracao'], '5')
    checked = answer(pack)
    checked['hda_duracao'].update(decisao='parcial', falas=['5'], justificativa='Investigou o intervalo.')
    result = feedback.evaluate(pack, lambda _: json.dumps(first), verify=review_reply(checked))
    assert result['avaliacao']['hda_duracao']['nivel'] == 2


ROTEIRO_ITENS = json.loads((ROOT / 'examples/roteiro_respiratorio.json').read_text())['itens']


def mini_pack(*turns):
    falas = [{'id': str(index), 'speaker': speaker, 'text': text, 'qualidade_incompleta': text == '[inaudível]'}
             for index, (speaker, text) in enumerate(turns, start=1)]
    return {'falas': falas, 'itens_roteiro': ROTEIRO_ITENS, 'transcricao_completa': True}


@pytest.mark.parametrize(('context', 'question', 'axis', 'expected'), [
    ('Bom dia. É essa tosse seca que não me deixa em paz.', 'Então já são umas três semanas tossindo direto, é isso?',
     'duracao', True),
    ('Uma tosse chata.', 'Quando ela começou e quanto tempo já tem, desde então?', 'inicio', True),
    ('Uma tosse chata.', 'Quando ela começou e quanto tempo já tem, desde então?', 'duracao', True),
    ('Estou tossindo.', 'Isso tem uns 10 dias?', 'duracao', True),
    ('Estou tossindo.', 'Você lembra o dia em que a tosse apareceu?', 'inicio', True),
    ('Estou tossindo.', 'Começou na quinta mesmo?', 'inicio', True),
    ('Estou tossindo.', 'Começou quando?', 'inicio', True),
    ('Assim está melhor.', 'E já está com ela há quanto tempo?', 'duracao', True),
    ('Não, nenhuma.', 'Começou quando?', 'inicio', True),
    ('Tive febre semana passada.', 'A febre começou quando?', 'inicio', False),
    ('Tive febre semana passada.', 'E quanto tempo a febre durou?', 'duracao', False),
    ('Tenho espirrado.', 'Desde quando você sente o cansaço?', 'inicio', False),
    ('Tenho pressão alta.', 'Desde quando você tem esse diagnóstico?', 'inicio', False),
    ('Tomo losartana.', 'Desde quando você toma esse remédio?', 'inicio', False),
    ('Estou tossindo.', 'É a primeira vez que você vem aqui?', 'inicio', False),
    ('Estou tossindo.', 'Quanto tempo depois da faxina a tosse começou?', 'duracao', False),
    ('Estou tossindo.', 'Faz tempo que tosse?', 'duracao', False),
])
def test_temporal_guard_reads_subject_and_axis(context, question, axis, expected):
    pack = mini_pack(('student', 'O que trouxe você?'), ('patient', context), ('student', question))
    assert feedback.temporal_cough_evidence(pack, '3', axis) is expected


def test_temporal_guard_rejects_inaudible_turn():
    pack = mini_pack(('patient', 'Estou tossindo.'), ('student', '[inaudível]'))
    assert not feedback.temporal_cough_evidence(pack, '2', 'inicio')


@pytest.mark.parametrize(('turns', 'expected'), [
    ((('student', 'Algum remédio já te fez mal, deu coceira, inchaço, alguma reação?'),), True),
    ((('student', 'Você tem alergia? Usa algum remédio?'),), True),
    ((('student', 'Você tem alergia a dipirona?'),), True),
    ((('patient', 'Ah, sou alérgico a penicilina.'), ('student', 'Você comentou uma alergia. Confere?')), True),
    ((('patient', 'Tenho rinite.'), ('student', 'Você comentou uma alergia. Confere?')), False),
    ((('student', 'Você tem alergia alimentar? Usa algum remédio?'),), False),
    ((('student', 'Tomou remédio? Tem manchas no corpo?'),), False),
    ((('patient', 'Sou alérgico a penicilina, viu.'), ('student', 'Tá. Teve febre?')), False),
])
def test_allergy_guard_accepts_drug_reactions_and_confirmations(turns, expected):
    pack = mini_pack(*turns)
    assert feedback.allergy_evidence(pack, pack['falas'][-1]['id']) is expected
