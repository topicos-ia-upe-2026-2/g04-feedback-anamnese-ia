"""Register inputs and evaluate the independent synthetic R6 and its controls."""

import argparse
import gc
import re
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from motor import pilot_profiles, pilot_pt
from motor.anamnese import canonicalize_cmas_output, load_aliases
from motor.cmas_concept_composition import compose_explicit_concept
from motor.cmas_concept_refinement import refine_acts, refinement_requests
from motor.cmas_profile import CLASSIFICATION_BASELINE, inference_options
from motor.cmas_refinement_train import ROOT, SOURCES
from motor.data import read_jsonl, sha256
from motor.evaluate import act_set, score_predictions
from motor.experiment_pt import adapter_hashes, candidate_extractor, write_once
from motor.model import pinned_model_path
from motor.pilot_pt import (
    CONFIG,
    acceptance,
    check_annotations,
    compare_spans,
    critical_report,
    load_classifier,
    read_json,
    read_segment_dialogues,
    score_dialogues,
)
from motor.prepare_pt import generate_batch
from motor.segment_type import assert_segment_groups_disjoint, segment_groups

SCOPE = Path('configs/cmas_candidato_escopo_r5.json')
RUN = ROOT / 'refinador'
WEIGHTS = RUN / 'adapters/0000120_adapters.safetensors'
REFERENCE = Path('examples/classificacao_piloto/valid_contexto_r6.jsonl')
REFINEMENT = Path('motor/cmas_concept_refinement.py')
REGISTRATION = ROOT / 'registro_r6.json'
RESULT = ROOT / 'validacao_r6.json'
BATCH_SIZE = 4


def shared_configuration():
    return pilot_profiles.resolve_comparison(SimpleNamespace(candidate_profile=SCOPE,
        baseline_profile=CLASSIFICATION_BASELINE, config=CONFIG))


def fingerprint(selection, protocol):
    return {
        'selection': selection,
        'protocol': protocol,
        'refiner': adapter_hashes(WEIGHTS.parent, WEIGHTS.name),
        'refiner_source_sha256': sha256(REFINEMENT),
        'composition_source_sha256': sha256(Path('motor/cmas_concept_composition.py')),
        'candidate': 'refinador_com_composicao_explicita',
        'runner_sha256': sha256(Path(__file__)),
        'refiner_training_groups_sha256': sha256(RUN / 'training_groups.json'),
        'refiner_training_receipt_sha256': sha256(RUN / 'training.json'),
        'batch_size': BATCH_SIZE,
    }


def words(text):
    return tuple(re.findall(r'\w+', text.casefold()))


def dedup_count(rows):
    def questions(dialogues):
        return {words(turn['text'][part['inicio']:part['fim']]) for row in dialogues for turn in row['turns']
                for part in turn['trechos'] if 'acts' in part}

    seen = set()
    for source, _ in SOURCES:
        seen.update(questions(read_segment_dialogues(source, allow_inconclusive=True)))
    for path in (Path('data/cmas-otimizacao-r4/balanced_pt/train_rows.jsonl'),
                 Path('data/cmas-otimizacao-r4/valid_loss_rows.jsonl')):
        seen.update(words(row['text']) for row in read_jsonl(path))
    return sum(len(tokens) >= 4 for tokens in questions(rows) & seen)


def freeze(paths):
    if REFERENCE.exists() or REGISTRATION.exists():
        raise FileExistsError('O registro R6 já existe')
    training = read_json(RUN / 'training.json')
    if (training['iterations_completed'] != 120 or training['exit_code'] != 0
            or training['inputs_sha256'] != sha256(RUN / 'entradas.json')
            or training['runtime_sha256'] != sha256(RUN / 'runtime.yaml')):
        raise ValueError('O refinador registrado precisa estar treinado e ter recibos íntegros')
    _, _, selection, protocol = shared_configuration()
    # Fix parameters and checkpoint before opening any reference text or labels.
    record = fingerprint(selection, protocol)
    record['blind_author_assets'] = {path.name: sha256(path) for path in paths}
    write_once(REGISTRATION, record)
    with REFERENCE.open('xb') as stream:
        for path in paths:
            stream.write(path.read_bytes().rstrip(b'\n') + b'\n')
    write_once(ROOT / 'integridade_referencia.json', {
        'registered_sha256': sha256(REGISTRATION), 'validation_sha256': sha256(REFERENCE),
    })


def validation_rows(systems):
    integrity = read_json(ROOT / 'integridade_referencia.json')
    if integrity != {'registered_sha256': sha256(REGISTRATION), 'validation_sha256': sha256(REFERENCE)}:
        raise ValueError('Entrada diferente da referência R6 registrada')
    rows = read_segment_dialogues(REFERENCE, allow_inconclusive=True)
    count = check_annotations(rows)
    groups = segment_groups(rows)
    for training in [*pilot_profiles.profile_training_groups(systems), read_json(RUN / 'training_groups.json')]:
        assert_segment_groups_disjoint(training, groups)
    if len(rows) < 24 or count < 100 or any(row.get('synthetic') is not True or row.get('independent_human') is not False
                                          for row in rows):
        raise ValueError('A referência R6 não atende à composição sintética registrada')
    if dedup_count(rows):
        raise ValueError('Pergunta de quatro palavras ou mais repetida entre a referência R6 e o treino')
    return rows, count


def bounded_generate(backend, messages, max_tokens, batch_size):
    result = []
    chunk = batch_size * 6
    for index in range(0, len(messages), chunk):
        result.extend(generate_batch(backend, messages[index:index + chunk], max_tokens, batch_size))
        print(f'Inferência: {len(result)}/{len(messages)}', flush=True)
    return result


def refined(predictions, aliases):
    requests = list(refinement_requests(predictions))
    revised = deepcopy(predictions)
    changes = Counter()
    with candidate_extractor(WEIGHTS.parent, WEIGHTS.name, pinned_model_path()) as backend:
        generated = bounded_generate(backend, [entry[-1] for entry in requests], 96, BATCH_SIZE)
    for (indices, _, _), raw in zip(requests, generated, strict=True):
        dialogue, turn, part = indices
        span = revised[dialogue]['turns'][turn]['trechos'][part]
        before = span['atos_cmas']
        after = refine_acts(before, raw)
        if after != before:
            span.setdefault('atos_cmas_brutos', before)
            span['atos_cmas'] = after
        changes['invalid_fallback' if after is before else 'changed' if after != before else 'kept'] += 1
    return sync_acts(revised, aliases), dict(changes)


def sync_acts(predictions, aliases):
    for dialogue in predictions:
        for turn in dialogue['turns']:
            if turn['atos_cmas'] is not None and turn['trechos']:
                turn['atos_cmas'] = [act for span in turn['trechos'] for act in span['atos_cmas'] or []]
    return [canonicalize_cmas_output(row, aliases) for row in predictions]


def composed(predictions, aliases):
    revised = deepcopy(predictions)
    changed = 0
    for dialogue in revised:
        for turn in dialogue['turns']:
            for span in turn['trechos']:
                before = span['atos_cmas']
                if not before:
                    continue
                after = compose_explicit_concept(span['text'], before)
                if after != before:
                    span.setdefault('atos_cmas_brutos', before)
                    span['atos_cmas'] = after
                    changed += 1
    return sync_acts(revised, aliases), changed


def distinct_attributes(rows, predictions, aliases):
    expected, actual = [], []
    for _, gold, pred, _ in compare_spans(rows, predictions):
        targets = gold.get('acts', [])
        if len(targets) > 1 and len({tuple(sorted(t['attributes'])) for t in targets}) > 1:
            expected.append(pilot_pt.equivalent_acts(targets, aliases))
            actual.append(pred.get('atos_cmas'))
    scores = score_predictions(expected, actual)
    scores['exact_questions'] = sum(p is not None and act_set(p) == act_set(g)
                                    for g, p in zip(expected, actual, strict=True))
    return scores


def evaluate():
    import mlx.core as mx

    if RESULT.exists():
        raise FileExistsError(RESULT)
    systems, candidate, selection, protocol = shared_configuration()
    register = read_json(REGISTRATION)
    if fingerprint(selection, protocol) != {key: value for key, value in register.items() if key != 'blind_author_assets'}:
        raise ValueError('Modelo ou código diferente do congelado para o R6')
    rows, questions = validation_rows(systems)
    classifier = load_classifier(candidate['type_model'], rows)
    aliases = load_aliases(candidate['aliases'])
    targets = read_json(CONFIG)['targets']
    if classifier.threshold != .28:
        raise ValueError('Limiar diferente do aprovado')
    mx.set_cache_limit(256 * 1024 * 1024)
    study = {'r5_escopo': candidate, 'bilingue_700': systems['bilingue_700']}
    predictions, timings = {}, {}
    for name, spec in study.items():
        path = ROOT / f'predicoes_r6_{name}.json'
        if path.exists():
            cached = read_json(path)
            if cached['registration_sha256'] != sha256(REGISTRATION):
                raise ValueError('As predições em disco pertencem a outro registro')
            predictions[name], timings[name] = cached['predictions'], cached['timing']
            continue
        with patch.object(pilot_pt, 'generate_batch', bounded_generate):
            (_, output, timing), = pilot_profiles.prediction_runs(rows, classifier, {name: spec}, aliases, BATCH_SIZE)
        predictions[name], timings[name] = output, timing
        write_once(path, {'registration_sha256': sha256(REGISTRATION), 'predictions': output, 'timing': timing})
        print(f'Extração concluída: {name}', flush=True)
        gc.collect()
        mx.clear_cache()
    refiner_path = ROOT / 'predicoes_r6_refinador.json'
    registration_sha = sha256(REGISTRATION)
    if refiner_path.exists():
        cached = read_json(refiner_path)
        if cached['registration_sha256'] != registration_sha:
            raise ValueError('O refinamento em disco pertence a outro registro')
        predictions['refinador'], timings['refinador'] = cached['predictions'], cached['timing']
        changes = cached['refinements']
    else:
        start = time.monotonic()
        predictions['refinador'], changes = refined(predictions['r5_escopo'], aliases)
        timings['refinador'] = {'refinement_seconds': time.monotonic()-start, 'primary': timings['r5_escopo']}
        write_once(refiner_path, {'registration_sha256': registration_sha, 'refinements': changes,
                                  'predictions': predictions['refinador'], 'timing': timings['refinador']})
    for name, seed in (('candidato', 'refinador'), ('composicao', 'r5_escopo')):
        path = ROOT / f'predicoes_r6_{name}.json'
        start = time.monotonic()
        predictions[name], edits = composed(predictions[seed], aliases)
        timings[name] = {'composition_seconds': time.monotonic()-start, **timings[seed]}
        asset = {'registration_sha256': registration_sha, 'predictions': predictions[name], 'timing': timings[name]}
        if path.exists():
            cached = read_json(path)
            if cached['registration_sha256'] != registration_sha or cached['predictions'] != predictions[name]:
                raise ValueError('A composição em disco não equivale à execução atual')
            timings[name] = cached['timing']
        else:
            write_once(path, asset)
        if name == 'candidato':
            composed_questions = edits
        else:
            direct_composed = edits
    reports, counts = {}, {}
    for name, predicted in predictions.items():
        spec = study.get(name, candidate)
        metrics = score_dialogues(rows, predicted, aliases)
        metrics['diagnostics'] = pilot_profiles.extraction_diagnostics(compare_spans(rows, predicted), aliases=aliases)
        metrics['distinct_attributes'] = distinct_attributes(rows, predicted, aliases)
        critical = critical_report(classifier, inference=inference_options(spec, aliases))
        reports[name] = {'metrics': metrics, 'critical': critical, 'criteria': acceptance(metrics, critical, targets),
                         'critical_scope': 'roteamento_e_extrator_primario',
                         'timing': timings[name], 'prediction_sha256': sha256(ROOT / f'predicoes_r6_{name}.json')}
        counts[name] = pilot_profiles.dialogue_counts(rows, predicted, aliases)
        exact = metrics['cmas']['exact']
        print(name, metrics['macro_f1'], metrics['coverage'], exact['slot_value_micro']['f1'],
              exact['attribute_micro']['f1'], flush=True)
    bootstrap = pilot_profiles.paired_bootstrap(counts)
    write_once(RESULT, {
        'phase': 'validacao_sintetica', 'independent_human_reference': False,
        'registration_sha256': sha256(REGISTRATION), 'validation_sha256': sha256(REFERENCE),
        'dialogues': len(rows), 'questions': questions, 'exact_question_overlaps': 0,
        'refinements': changes, 'composition_edits': {'after_refiner': composed_questions, 'direct': direct_composed},
        'systems': reports, 'paired_bootstrap': bootstrap,
        'promotion': pilot_profiles.promotion_report(reports, bootstrap, final=False),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, nargs='+')
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        evaluate()


if __name__ == '__main__':
    main()
