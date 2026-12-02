import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from motor import prepare_pt
from motor.data import read_jsonl, write_jsonl


def act(slot='symptom', attributes=()):
    return {'slot': slot, 'value': 'cough', 'attributes': list(attributes)}


def row(key, acts):
    return {'dialogue_id': 'd', 'uid': str(key), 'acts': acts}


class PreparePortugueseTests(unittest.TestCase):
    def test_balanced_sample_is_reproducible_and_keeps_negatives_and_attributes(self):
        rows = [row(i, []) for i in range(5)]
        rows += [row(i, [act()]) for i in range(5, 15)]
        rows += [row(i, [act(attributes=('duration check',))]) for i in range(15, 20)]
        rows += [row(20, [act(), act('medical test')])]
        sample = prepare_pt.balanced_sample(rows, 10, seed=42)
        self.assertEqual(sample, prepare_pt.balanced_sample(list(reversed(rows)), 10, seed=42))
        self.assertEqual(sum(not r['acts'] for r in sample), 2)
        self.assertGreaterEqual(sum(any(a['attributes'] for a in r['acts']) for r in sample), 3)
        self.assertIn('20', {r['uid'] for r in sample})
        self.assertEqual(len({r['uid'] for r in sample}), 10)

    def test_split_keeps_duplicate_dialogues_together(self):
        rows = [
            {'group_id': g, 'dialogue_id': d, 'uid': '1'}
            for g, d in (('a', 'a1'), ('a', 'a2'), ('b', 'b'), ('c', 'c'))
        ]
        loss, selection = prepare_pt.split_validation(rows, seed=42)
        self.assertFalse({r['group_id'] for r in loss} & {r['group_id'] for r in selection})
        self.assertEqual(len(loss) + len(selection), 4)

    def test_translation_requires_current_and_context_but_preserves_gold(self):
        original = {
            'dialogue_id': 'd', 'uid': '2', 'language': 'en', 'text': 'For how long?',
            'history': [{'speaker': 'patient', 'text': 'I am coughing.'}],
            'acts': [act(attributes=('duration check',))],
        }
        with self.assertRaisesRegex(ValueError, 'Missing translation'):
            prepare_pt.translated_row(original, ('1',), {('d', '2'): 'Há quanto tempo?'})
        translated = prepare_pt.translated_row(
            original, ('1',), {('d', '1'): 'Estou tossindo.', ('d', '2'): 'Ha\u0301  quanto tempo?'},
        )
        self.assertEqual(translated['language'], 'pt')
        self.assertEqual(translated['text'], 'Há quanto tempo?')
        self.assertEqual(translated['history'], [{'speaker': 'patient', 'text': 'Estou tossindo.'}])
        self.assertEqual(translated['acts'], original['acts'])
        self.assertEqual(translated['uid'], original['uid'])

    def test_audit_only_uses_validation_turns_and_categorizes_errors(self):
        gold = [dict(row(1, []), text='Hello', history=[]), dict(row(2, [act()]), text='Cough?', history=[])]
        predictions = [
            {'sample_id': 'd:1', 'prediction': [act()]},
            {'sample_id': 'd:2', 'prediction': None},
            {'sample_id': 'test:1', 'prediction': [act()]},
        ]
        queue = prepare_pt.review_queue(gold, predictions, 50, seed=42)
        self.assertEqual({r['sample_id'] for r in queue}, {'d:1', 'd:2'})
        self.assertEqual({r['error_kind'] for r in queue}, {'spurious_inquiry', 'invalid_output'})

    def test_translation_rejects_different_number_and_mismatched_source(self):
        request = prepare_pt.translation_request('d', '1', 'doctor', 'Two tablets, 25 mg?')
        with self.assertRaisesRegex(ValueError, 'Numeric content'):
            prepare_pt.validate_translation(dict(request, translation='Dois comprimidos, 50 mg?'), request)
        with self.assertRaisesRegex(ValueError, 'Source hash'):
            prepare_pt.validate_translation(
                dict(request, source_sha256='old', translation='Dois comprimidos, 25 mg?'), request,
            )

    def test_translation_cache_refuses_changed_local_model(self):
        request = prepare_pt.translation_request('d', '1', 'doctor', 'Are you coughing?')
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text('{}')
            weights = model / 'model.safetensors'
            weights.write_bytes(b'original')
            cache = root / 'translations.jsonl'
            with patch.object(prepare_pt, 'MLXExtractor'), patch.object(
                prepare_pt, 'generate_batch', return_value=['"Você está tossindo?"'],
            ):
                self.assertEqual(prepare_pt.translate_locally([request], cache, model_path=model), (1, []))
                weights.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'different recipe'):
                    prepare_pt.translate_locally([request], cache, model_path=model)

    def test_build_preserves_train_ids_and_bilingual_validation_pairs(self):
        datasets, dialogues = {}, {}
        for split, groups in (('train', 3), ('valid', 2), ('test', 1)):
            datasets[split] = []
            for group in range(groups):
                dialogue_id = f'{split}_{group}'
                utterances = []
                for index in range(6):
                    text = f'{split}, {group}, turn {index}?'
                    uid = str(index)
                    utterances.append({'speaker': 'doctor', 'uttr_id': index, 'text': text})
                    acts = [act(attributes=('duration check',))] if index % 2 else []
                    history = [{'speaker': 'doctor', 'text': item['text']} for item in utterances[:-1][-2:]]
                    datasets[split].append({'dialogue_id': dialogue_id, 'uid': uid, 'text': text,
                                            'history': history, 'acts': acts})
                dialogues[dialogue_id] = {'utterances': utterances}
        plan = prepare_pt.make_plan(datasets, dialogues, size=10)
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            translations = output / 'translations.jsonl'
            write_jsonl(translations, [dict(req, translation=req['source_text'].replace('turn', 'fala'))
                                       for req in plan.requests])
            manifest = prepare_pt.build(output, plan, translations, None, 42, {})
            balanced = read_jsonl(output / 'balanced_en/train_rows.jsonl')
            bilingual = read_jsonl(output / 'balanced_pt/train_rows.jsonl')
            self.assertEqual([prepare_pt.row_key(r) for r in balanced],
                             [prepare_pt.row_key(r) for r in bilingual])
            self.assertEqual(manifest['files']['balanced_pt/train_rows.jsonl']['language_counts'],
                             {'en': 5, 'pt': 5})
            for name in ('valid_loss_rows.jsonl', 'valid_selection_rows.jsonl'):
                rows = read_jsonl(output / name)
                self.assertEqual({prepare_pt.row_key(r) for r in rows if r['language'] == 'en'},
                                 {prepare_pt.row_key(r) for r in rows if r['language'] == 'pt'})
            self.assertFalse(manifest['translation_review']['complete'])


if __name__ == '__main__':
    unittest.main()
