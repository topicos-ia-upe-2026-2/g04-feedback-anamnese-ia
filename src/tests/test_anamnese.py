import unittest
from unittest.mock import patch

ROTEIRO = {
    'id': 'respiratorio',
    'itens': [
        {'id': 'tosse', 'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']},
        {'id': 'medicamentos', 'slot': 'medication', 'attributes': []},
    ],
}


def turn(identifier, speaker, text):
    return {'id': identifier, 'speaker': speaker, 'text': text}


def dialogue(*turns):
    return {'dialogue_id': 'caso', 'turns': list(turns)}


class AnamneseTest(unittest.TestCase):
    def test_student_history_matches_meditod_training_prompt(self):
        from motor.model import build_messages

        text = 'E faz quanto tempo?'
        self.assertEqual(
            build_messages(text, [{'speaker': 'student', 'text': 'Me conte.'}]),
            build_messages(text, [{'speaker': 'doctor', 'text': 'Me conte.'}]),
        )

    def test_integrates_turns_and_preserves_evidence_and_roles(self):
        from motor.anamnese import classify_dialogue

        kinds = {'Oi.': 'outra_fala', 'Tenho tosse.': 'relato_espontaneo',
                 'E faz quanto tempo?': 'pergunta', 'Dois dias.': 'resposta',
                 'Posso beber água?': 'pergunta', 'Você usa algum remédio?': 'pergunta'}
        calls = []

        def classify(text, speaker, history):
            return kinds[text]

        def extract(text, history):
            calls.append((text, history))
            if text == 'E faz quanto tempo?':
                return [{'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']}]
            return [{'slot': 'medication', 'value': '', 'attributes': []}]

        source = dialogue(turn('1', 'student', 'Oi.'), turn('2', 'patient', 'Tenho tosse.'),
                          turn('3', 'student', 'E faz quanto tempo?'), turn('4', 'patient', 'Dois dias.'),
                          turn('5', 'patient', 'Posso beber água?'),
                          turn('6', 'student', 'Você usa algum remédio?'))
        result = classify_dialogue(source, classify, extract, ROTEIRO)
        self.assertEqual([row['id'] for row in result['turns']], list('123456'))
        self.assertTrue(all('trechos' not in row for row in result['turns']))
        self.assertEqual([row['tipo'] for row in result['turns']], list(kinds.values()))
        self.assertEqual(calls[0][1], [{'speaker': 'student', 'text': 'Oi.'},
                                        {'speaker': 'patient', 'text': 'Tenho tosse.'}])
        self.assertEqual(len(calls), 2)
        self.assertIsNone(result['turns'][4]['atos_cmas'])
        self.assertEqual(result['turns'][2]['itens_roteiro'], ['tosse'])
        self.assertEqual(result['resumo_roteiro'][0]['evidencias'], ['3'])
        self.assertEqual(result['resumo_roteiro'][0]['status'], 'investigado')

    def test_malformed_turns_and_model_output_never_become_omissions(self):
        from motor.anamnese import classify_dialogue
        from motor.model import parse_output

        def classify(text, speaker, history):
            return None if text == 'Talvez.' else 'pergunta'

        def extract(text, history):
            if text == 'Tema fora do roteiro?':
                return []
            raw = '[' if text == 'E a tosse?' else '[{"slot":"unknown","value":"","attributes":[]}]'
            return parse_output(raw)

        source = dialogue(turn('1', 'student', 'E a tosse?'), turn('2', 'student', 'Algo mais?'),
                          turn('3', None, 'Ainda tem.'), turn('4', 'patient', ' '),
                          turn('5', 'student', 'Talvez.'), turn('6', 'student', 'Tema fora do roteiro?'))
        result = classify_dialogue(source, classify, extract, ROTEIRO)
        rows = result['turns']
        self.assertEqual(rows[0]['tipo'], 'pergunta')
        self.assertEqual(rows[0]['motivos'], ['json_cmas_invalido'])
        self.assertEqual(rows[1]['motivos'], ['esquema_cmas_invalido'])
        self.assertIsNone(rows[0]['atos_cmas'])
        self.assertEqual(rows[2]['motivos'], ['falante_indefinido'])
        self.assertEqual(rows[3]['motivos'], ['fala_vazia'])
        self.assertEqual(rows[4]['motivos'], ['baixa_confianca_tipo'])
        self.assertEqual(rows[5]['atos_cmas'], [])
        self.assertTrue(all(item['status'] == 'inconclusivo' for item in result['resumo_roteiro']))

    def test_rejects_duplicate_ids_before_calling_model(self):
        from motor.anamnese import classify_dialogue

        def fail(*args):
            self.fail('Falante duplicado deve falhar antes de chamar o modelo')

        with self.assertRaisesRegex(ValueError, 'repetido'):
            classify_dialogue(dialogue(turn('1', 'student', 'Oi.'), turn('1', 'patient', 'Oi.')),
                              fail, fail, ROTEIRO)

    def test_interrupted_turn_is_inconclusive_and_does_not_supply_context(self):
        from motor.anamnese import classify_dialogue

        contexts = []

        def classify(text, speaker, history):
            contexts.append(history)
            return 'outra_fala'

        source = dialogue(dict(turn('1', 'student', 'E a...'), qualidade='interrompida'),
                          turn('2', 'student', 'Vou anotar.'))
        result = classify_dialogue(source, classify, lambda *args: [], ROTEIRO)
        self.assertEqual(contexts, [[]])
        self.assertEqual(result['turns'][0]['motivos'], ['fala_interrompida'])
        self.assertEqual(result['turns'][0]['status_cmas'], 'inconclusivo')
        self.assertEqual(result['resumo_roteiro'][0]['status'], 'inconclusivo')

    def test_unavailable_extractor_preserves_type_for_all_turns(self):
        from motor.anamnese import classify_dialogue, local_extractor

        source = dialogue(turn('1', 'student', 'Quando a tosse começou?'),
                          turn('2', 'patient', 'Ontem.'), turn('3', 'student', 'Você usa remédio?'))

        def classify(text, speaker, history):
            return 'pergunta' if speaker == 'student' else 'resposta'

        with patch('motor.anamnese.get_extractor', side_effect=ImportError) as load:
            result = classify_dialogue(source, classify, local_extractor('modelo'), ROTEIRO)
        self.assertEqual(load.call_count, 1)
        self.assertEqual([row['tipo'] for row in result['turns']], ['pergunta', 'resposta', 'pergunta'])
        self.assertEqual([row['status_cmas'] for row in result['turns']],
                         ['inconclusivo', 'nao_aplicavel', 'inconclusivo'])

    def test_collects_attributes_across_questions_and_specific_mapping_wins(self):
        from motor.anamnese import classify_dialogue

        roteiro = {'id': 'caso', 'itens': [
            {'id': 'queixa', 'slot': 'symptom', 'value': 'cough',
             'attributes': ['when check', 'duration check']},
            {'id': 'outros_sintomas', 'slot': 'symptom', 'attributes': []},
        ]}

        def extract(text, history):
            if text == 'Quando começou a tosse?':
                return [{'slot': 'symptom', 'value': 'cough', 'attributes': ['when check']},
                        {'slot': 'symptom', 'value': 'fever', 'attributes': []}]
            return [{'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']}]

        source = dialogue(turn('a', 'student', 'Quando começou a tosse?'),
                          turn('b', 'student', 'E faz quanto tempo?'))
        result = classify_dialogue(source, lambda *args: 'pergunta', extract, roteiro)
        self.assertEqual(result['turns'][0]['itens_roteiro'], ['queixa', 'outros_sintomas'])
        self.assertEqual(result['resumo_roteiro'][0]['status'], 'investigado')
        self.assertEqual(result['resumo_roteiro'][0]['evidencias'], ['a', 'b'])
        self.assertEqual(result['resumo_roteiro'][1]['evidencias'], ['a'])

    def test_segment_model_preserves_original_offsets_and_uses_rolling_context(self):
        from motor.anamnese import classify_dialogue

        labels = {'Quando começou?': 'pergunta', 'Quatro dias.': 'resposta',
                  'Posso beber água?': 'pergunta', 'Certo.': 'outra_fala',
                  'Você usa remédio?': 'pergunta'}
        classified, extracted = {}, {}

        def classify(text, speaker, history):
            classified[text] = history
            return labels[text]

        def extract(text, history):
            extracted[text] = history
            if text == 'Você usa remédio?':
                return [{'slot': 'medication', 'value': '', 'attributes': []}]
            return []

        classify.unit = 'segment'
        mixed = 'Quatro dias.  Posso beber a\u0301gua?'
        source = dialogue(turn('1', 'student', 'Quando começou?'), turn('2', 'patient', mixed),
                          turn('3', 'student', 'Certo. Você usa remédio?'))
        output = classify_dialogue(source, classify, extract, ROTEIRO)
        self.assertEqual([row['id'] for row in output['turns']], ['1', '2', '3'])
        patient = output['turns'][1]
        self.assertEqual(patient['text'], mixed)
        self.assertEqual(patient['tipo'], 'pergunta')
        self.assertEqual(patient['status_cmas'], 'nao_aplicavel')
        self.assertEqual([row['tipo'] for row in patient['trechos']], ['resposta', 'pergunta'])
        self.assertEqual([mixed[row['inicio']:row['fim']] for row in patient['trechos']],
                         ['Quatro dias.', 'Posso beber a\u0301gua?'])
        self.assertEqual(classified['Posso beber água?'], [
            {'speaker': 'student', 'text': 'Quando começou?'},
            {'speaker': 'patient', 'text': 'Quatro dias.'},
        ])
        self.assertEqual(extracted['Você usa remédio?'], [
            {'speaker': 'student', 'text': 'Quando começou?'},
            {'speaker': 'patient', 'text': 'Quatro dias. Posso beber água?'},
        ])
        self.assertEqual(set(extracted), {'Quando começou?', 'Você usa remédio?'})
        self.assertEqual(output['turns'][2]['trechos'][1]['itens_roteiro'], ['medicamentos'])
        self.assertEqual(output['resumo_roteiro'][1]['evidencias_trechos'],
                         [{'fala_id': '3', 'inicio': 7, 'fim': 24}])

    def test_segment_model_preserves_valid_evidence_when_extraction_or_input_fails(self):
        from motor.anamnese import classify_dialogue
        from motor.model import parse_output

        contexts = {}

        def classify(text, speaker, history):
            contexts[text] = history
            return 'pergunta'

        def extract(text, history):
            if text == 'Quando começou?':
                return parse_output('[')
            return [{'slot': 'medication', 'value': '', 'attributes': []}]

        classify.unit = 'segment'
        source = dialogue(dict(turn('a', 'student', 'E a respiração...'), qualidade='interrompida'),
                          turn('b', 'student', 'Quando começou? [inaudível]. Já tomou remédio?'))
        output = classify_dialogue(source, classify, extract, ROTEIRO)
        first, second = output['turns']
        self.assertEqual(first['motivos'], ['fala_interrompida'])
        self.assertEqual(second['tipo'], 'pergunta')
        self.assertEqual(second['status_tipo'], 'inconclusivo')
        self.assertEqual(second['status_cmas'], 'inconclusivo')
        self.assertEqual(second['itens_roteiro'], ['medicamentos'])
        self.assertEqual([entry['status_cmas'] for entry in second['trechos']],
                         ['inconclusivo', 'inconclusivo', 'ok'])
        self.assertEqual(second['atos_cmas'], second['trechos'][-1]['atos_cmas'])
        self.assertEqual(contexts['Quando começou?'], [])
        self.assertEqual(contexts['Já tomou remédio?'], [{'speaker': 'student', 'text': 'Quando começou?'}])
        self.assertEqual([item['status'] for item in output['resumo_roteiro']], ['inconclusivo', 'investigado'])
