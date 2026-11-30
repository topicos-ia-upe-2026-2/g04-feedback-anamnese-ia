"""Regression checks for checkpoint selection and end-to-end scoring."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from motor.data import sha256
from motor.experiment_pt import (
    Extractions,
    archive_incomplete_run,
    check_group_boundaries,
    choose_checkpoint,
    evaluate,
    evaluate_rows,
    frozen_protocol,
    load_independent_rows,
    load_type_model,
    measure,
    select_few_shot,
    training_examples,
)

ACT = {'slot': 'symptom', 'value': 'cough', 'attributes': ['duration check']}


def row(uid, acts, group='g', language='pt'):
    return {
        'dialogue_id': group, 'group_id': group, 'uid': uid, 'language': language,
        'text': uid, 'history': [{'speaker': 'doctor', 'text': 'contexto'}], 'acts': acts,
    }


def metrics(item=.60, attr=.40, false=.10, valid=.99):
    return {
        'slot_value_micro': {'f1': item},
        'attribute_micro': {'f1': attr},
        'false_inquiry_rate': false,
        'json_schema_valid_rate': valid,
    }


class ExperimentTest(unittest.TestCase):
    def test_training_budget_counts_every_row_in_a_batch(self):
        self.assertEqual(training_examples(1200, 1200, 600, 2), 1200)
        self.assertEqual(training_examples(1000, 1000, 800, 1), 800)
        with self.assertRaisesRegex(ValueError, 'orçamento'):
            training_examples(1200, 1200, 601, 2)
        with self.assertRaisesRegex(ValueError, 'orçamento'):
            training_examples(1199, 1200, 599, 2)
        with self.assertRaisesRegex(ValueError, 'orçamento'):
            training_examples(1200, 1200, 600, 0)

    def test_whole_turn_experiment_rejects_segment_classifier(self):
        with patch('motor.turn_type.TurnTypeModel.load', return_value=SimpleNamespace(unit='segment')), \
                self.assertRaisesRegex(ValueError, 'por fala'):
            load_type_model('tipo.json')

    def test_failure_and_abstention_count_toward_missed_questions(self):
        rows = [row('valid', [ACT]), row('abstain', [ACT]), row('bad', [ACT]),
                row('skipped', []), row('invented', [])]
        predictions = Extractions([[ACT], None, None, [], [ACT]],
                                  ['valid', 'abstained', 'invalid', 'filtered', 'valid'])
        summary = measure(rows, predictions)
        self.assertEqual(summary['attribute_micro']['fn'], 2)
        self.assertEqual(summary['per_attribute']['duration check']['fn'], 2)
        self.assertEqual(summary['json_schema_valid_rate'], 2 / 3)
        self.assertEqual(summary['false_inquiry_rate'], 1 / 2)
        self.assertEqual(summary['exact_turn_accuracy'], 2 / 5)
        self.assertEqual(summary['abstained'], 1)

    def test_gate_uses_student_role_and_reuses_raw_extraction(self):
        rows = [row('pergunta', [ACT]), row('outra_fala', [ACT]), row('incerta', [ACT])]
        called = []

        def predict(text, history):
            called.append(text)
            return [ACT]

        def classify(text, speaker, history):
            self.assertEqual(speaker, 'student')
            self.assertEqual(history[0]['speaker'], 'student')
            return text if text != 'incerta' else None

        summary = evaluate_rows(rows, predict, classify)
        self.assertEqual(called, ['pergunta', 'outra_fala', 'incerta'])
        self.assertEqual(summary['extraction']['slot_value_micro']['tp'], 3)
        self.assertEqual(summary['dialogue_pipeline']['slot_value_micro']['fn'], 2)
        self.assertEqual(summary['dialogue_pipeline']['extraction_attempts'], 1)

    def test_checkpoint_requires_floor_and_breaks_ties_deterministically(self):
        ref = {'extraction': metrics(attr=.30)}
        rejected = {'variant': 'natural_en', 'iteration': 500,
                    'metrics': {'extraction': metrics(attr=.90, false=.16)}}
        first = {'variant': 'balanced_en', 'iteration': 500, 'metrics': {'extraction': metrics()}}
        later = {'variant': 'balanced_pt', 'iteration': 1000, 'metrics': {'extraction': metrics()}}
        self.assertEqual(choose_checkpoint([later, rejected, first], ref), first)
        self.assertIsNone(choose_checkpoint([rejected], ref))

    def test_shared_validation_group_is_rejected_even_with_distinct_turns(self):
        with self.assertRaisesRegex(ValueError, 'a'):
            check_group_boundaries(train=[row('x', [], 'b')], loss=[row('y', [], 'a')],
                                   selection=[row('z', [], 'a', 'en')])

    def test_retry_preserves_incomplete_attempt_and_completed_sibling(self):
        with TemporaryDirectory() as directory:
            artifacts = Path(directory)
            incomplete, complete = (artifacts / name for name in ('natural_en', 'balanced_en'))
            incomplete.mkdir()
            complete.mkdir()
            (incomplete / 'training.log').write_text('partial log')
            (complete / 'training.json').write_text(json.dumps({'exit_code': 0, 'iterations_completed': 2000}))
            archive_incomplete_run(incomplete, 2000)
            self.assertFalse(incomplete.exists())
            preserved = list(artifacts.glob('attempts/*/training.log'))
            self.assertEqual([path.read_text() for path in preserved], ['partial log'])
            with self.assertRaises(FileExistsError):
                archive_incomplete_run(complete, 2000)
            self.assertTrue(complete.is_dir())

    def test_evaluation_rejects_changes_to_frozen_independent_test(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            independent, roteiro = root / 'test.jsonl', root / 'roteiro.json'
            independent.write_text('old')
            roteiro.write_text('{}')
            manifest = root / 'manifest.json'
            manifest.write_text('{}')
            freeze = {'selected': {'variant': 'natural_en'}, 'protocol': frozen_protocol(roteiro),
                      'data_manifest_sha256': sha256(manifest), 'independent_sha256': sha256(independent)}
            (root / 'selection.json').write_text(json.dumps(freeze))
            independent.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'alterados após a seleção'):
                evaluate(root, root, independent, roteiro=roteiro)

    def test_independent_evaluation_rejects_renamed_training_dialogues(self):
        from motor.turn_type import grouped_keys

        turns = [{'id': '1', 'speaker': 'student', 'text': 'Quando começou a tosse?',
                  'tipo': 'pergunta', 'acts': [ACT]}]
        trained = {'dialogue_id': 'original', 'turns': turns}
        type_model = SimpleNamespace(fitted_groups={'train': grouped_keys([trained])})
        with TemporaryDirectory() as directory:
            independent = Path(directory) / 'test.jsonl'
            independent.write_text(json.dumps(dict(trained, dialogue_id='renamed')) + '\n')
            with self.assertRaisesRegex(ValueError, 'repetido entre partições'):
                load_independent_rows(independent, type_model)

    def test_few_shot_includes_negative_and_distinct_training_ids(self):
        rows = [row('other', [ACT]), row('empty', []), row('attr', [ACT]),
                row('no_attr', [{'slot': 'habit', 'value': 'smoking', 'attributes': []}]),
                row('english', [ACT], language='en')]
        shots = select_few_shot(rows)
        self.assertEqual(len({shot['uid'] for shot in shots}), 4)
        self.assertEqual({shot['language'] for shot in shots}, {'pt'})
        self.assertTrue(any(not shot['acts'] for shot in shots))
        english_shots = select_few_shot(
            [dict(shot, language='en') for shot in shots], language='en')
        self.assertEqual({shot['language'] for shot in english_shots}, {'en'})
