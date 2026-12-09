"""Compare a strict JSON retry and the development-selected history on fresh R7."""

import argparse
import gc
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from motor import cmas_refinement_evaluation as r6
from motor import pilot_profiles, pilot_pt
from motor.anamnese import load_aliases
from motor.cmas_profile import inference_options
from motor.cmas_refinement_attributes import refine_explicit_attribute
from motor.cmas_refinement_context import retry_invalid
from motor.cmas_refinement_grounding import ground_explicit_name
from motor.data import sha256
from motor.experiment_pt import write_once
from motor.pilot_pt import CONFIG, read_json
from motor.segment_type import assert_segment_groups_disjoint, segment_groups

ROOT = Path('artifacts/cmas-otimizacao-r7')
REFERENCE = Path('examples/classificacao_piloto/valid_contexto_r7.jsonl')
REGISTRATION = ROOT/'registro_r7.json'
RESULT = ROOT/'validacao_r7.json'
DEVELOPMENT = ROOT/'diagnostico_r6_passo60_historico4.json'
CONTEXT_CODE = Path('motor/cmas_refinement_context.py')


def signature():
    _, _, selection, protocol = r6.shared_configuration()
    return {
        'r6_selection': r6.fingerprint(selection, protocol), 'development_sha256': sha256(DEVELOPMENT),
        'candidate_strategy': 'extrator_r5_com_evidencia_explicita_de_conceito_e_atributo',
        'context_source_sha256': sha256(CONTEXT_CODE),
        'grounding_source_sha256': sha256(Path('motor/cmas_refinement_grounding.py')),
        'attributes_source_sha256': sha256(Path('motor/cmas_refinement_attributes.py')),
        'r6_validation_sha256': sha256(r6.RESULT),
        'runner_sha256': sha256(Path(__file__)), 'schema_retry': 'single_strict_retry_only_on_invalid',
    }


def freeze(paths):
    if REGISTRATION.exists() or REFERENCE.exists():
        raise FileExistsError('A validação R7 já foi registrada')
    pinned = signature()
    pinned['blind_author_assets'] = {path.name: sha256(path) for path in paths}
    write_once(REGISTRATION, pinned)
    with REFERENCE.open('xb') as stream:
        for path in paths:
            stream.write(path.read_bytes().rstrip(b'\n') + b'\n')
    write_once(ROOT/'integridade_referencia.json', {
        'registered_sha256': sha256(REGISTRATION), 'validation_sha256': sha256(REFERENCE),
    })


def exam_rows(systems):
    with patch.object(r6, 'REGISTRATION', REGISTRATION), patch.object(r6, 'ROOT', ROOT), patch.object(r6, 'REFERENCE', REFERENCE):
        rows, questions = r6.validation_rows(systems)
    previous = pilot_pt.read_segment_dialogues(r6.REFERENCE, allow_inconclusive=True)
    assert_segment_groups_disjoint(segment_groups(previous), segment_groups(rows))

    def questions_in(dialogues):
        return {tuple(re.findall(r'\w+', turn['text'][part['inicio']:part['fim']].casefold()))
                for row in dialogues for turn in row['turns'] for part in turn['trechos'] if 'acts' in part}

    repeated = {match for match in questions_in(rows) & questions_in(previous) if len(match) >= 4}
    if repeated:
        raise ValueError('O R7 tem pergunta de quatro palavras ou mais repetida do R6')
    return rows, questions


def grounded_outputs(original, aliases):
    updated = deepcopy(original)
    counts = Counter()
    for dialogue in updated:
        for turn in dialogue['turns']:
            for span in turn['trechos']:
                before = span['atos_cmas']
                if not before:
                    continue
                grounded = ground_explicit_name(span['text'], before)
                after = refine_explicit_attribute(span['text'], grounded)
                counts['concept_edits'] += grounded != before
                counts['attribute_edits'] += after != grounded
                if after != before:
                    span.setdefault('atos_cmas_brutos', before)
                    span['atos_cmas'] = after
    return r6.sync_acts(updated, aliases), dict(counts)


def evaluate():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    configured = read_json(REGISTRATION)
    if signature() != {key: val for key, val in configured.items() if key != 'blind_author_assets'}:
        raise ValueError('A configuração difere da registrada para o R7')
    systems, current, _, _ = r6.shared_configuration()
    rows, total = exam_rows(systems)
    aliases = load_aliases(current['aliases'])
    classifier = pilot_pt.load_classifier(current['type_model'], rows)
    targets = read_json(CONFIG)['targets']
    controls = {'r5_com_recuperacao': current, 'bilingue_700': systems['bilingue_700']}
    mx.set_cache_limit(256 * 1024 * 1024)
    signatures = {}
    predictions = {}
    counts = Counter()

    def with_retry(backend, messages, max_tokens, batch_size):
        generated, attempted, accepted = retry_invalid(r6.bounded_generate, backend, messages, max_tokens, batch_size)
        counts.update(attempts=attempted, valid_after_retry=accepted)
        return generated

    for name, profile in controls.items():
        path = ROOT/f'predicoes_r7_{name}.json'
        if not path.exists():
            generate = r6.bounded_generate if name == 'bilingue_700' else with_retry
            with patch.object(pilot_pt, 'generate_batch', generate):
                (_, output, timing), = pilot_profiles.prediction_runs(rows, classifier, {name: profile}, aliases, r6.BATCH_SIZE)
            write_once(path, {'registration_sha256': sha256(REGISTRATION), 'predictions': output, 'timing': timing,
                              'schema_retry': dict(counts) if name == 'r5_com_recuperacao' else {}})
        saved = read_json(path)
        if saved['registration_sha256'] != sha256(REGISTRATION):
            raise ValueError('Predições com registro incompatível')
        predictions[name] = saved['predictions']
        signatures[name] = sha256(path)
        if name == 'r5_com_recuperacao':
            counts = Counter(saved['schema_retry'])
        gc.collect()
        mx.clear_cache()

    path = ROOT/'predicoes_r7_candidato.json'
    if not path.exists():
        output, edits = grounded_outputs(predictions['r5_com_recuperacao'], aliases)
        write_once(path, {'registration_sha256': sha256(REGISTRATION), 'predictions': output, 'targeted_edits': edits})
    saved = read_json(path)
    if saved['registration_sha256'] != sha256(REGISTRATION):
        raise ValueError('Refinamento de outro registro')
    predictions['candidato'] = saved['predictions']
    signatures['candidato'] = sha256(path)
    results, per_dialogue = {}, {}
    for name, output in predictions.items():
        spec = controls.get(name, current)
        scores = pilot_pt.score_dialogues(rows, output, aliases)
        scores['diagnostics'] = pilot_profiles.extraction_diagnostics(pilot_pt.compare_spans(rows, output), aliases=aliases)
        scores['distinct_attributes'] = r6.distinct_attributes(rows, output, aliases)
        critical = pilot_pt.critical_report(classifier, inference=inference_options(spec, aliases))
        criteria = pilot_pt.acceptance(scores, critical, targets)
        results[name] = {'metrics': scores, 'criteria': criteria, 'critical': critical,
                         'critical_scope': 'roteamento_e_extrator_primario', 'prediction_sha256': signatures[name]}
        per_dialogue[name] = pilot_profiles.dialogue_counts(rows, output, aliases)
        exact = scores['cmas']['exact']
        print(name, scores['macro_f1'], scores['coverage'], scores['cmas']['valid_rate'], exact['slot_value_micro']['f1'],
              exact['attribute_micro']['f1'], flush=True)
    bootstrap = pilot_profiles.paired_bootstrap(per_dialogue)
    write_once(RESULT, {
        'phase': 'validacao_sintetica', 'independent_human_reference': False,
        'registration_sha256': sha256(REGISTRATION), 'validation_sha256': sha256(REFERENCE), 'dialogues': len(rows),
        'questions': total, 'exact_question_overlaps': 0, 'schema_retry': dict(counts),
        'targeted_edits': saved['targeted_edits'], 'systems': results,
        'paired_bootstrap': bootstrap, 'promotion': pilot_profiles.promotion_report(results, bootstrap, final=False),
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
