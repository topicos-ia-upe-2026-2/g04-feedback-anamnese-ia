"""Mede pistas de conceito e equivalências v4 com o checkpoint bilíngue na validação."""
import argparse
from pathlib import Path

from motor.anamnese import (
    DURATION_ALIASES,
    DURATION_CONTEXT,
    GROUNDED_ALIASES,
    GROUNDED_CONTEXT,
    load_aliases,
)
from motor.cmas_ablation import (
    ADAPTERS,
    BATCH_SIZE,
    REVISED_CONTEXT,
    TYPE_MODEL,
    VALIDATION,
)
from motor.data import EVIDENCE, sha256
from motor.evaluate import act_set
from motor.model import pinned_model_path
from motor.pilot_pt import (
    CONFIG,
    check_annotations,
    compare_spans,
    equivalent_acts,
    load_classifier,
    predict_validation_checkpoint,
    protocol_hashes,
    read_json,
    read_segment_dialogues,
    run_spec,
    score_dialogues,
    write_report,
)

PREVIOUS = EVIDENCE / 'classificacao_piloto/ablacao_duracao_coceira.json'


def audit():
    previous = read_json(PREVIOUS)
    spec = previous['checkpoint']
    adapter = ADAPTERS / spec['weights']
    if (previous['validation_sha256'] != sha256(VALIDATION)
            or previous['protocol']['aliases_sha256'] != sha256(DURATION_ALIASES)
            or spec != run_spec(adapter, TYPE_MODEL, spec['cmas_context'])):
        raise ValueError('O checkpoint, as equivalências v3 ou a validação mudaram desde a ablação')

    dialogues = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(dialogues)
    classifier = load_classifier(TYPE_MODEL, dialogues)
    contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT, GROUNDED_CONTEXT)
    v3 = load_aliases(DURATION_ALIASES)
    v4 = load_aliases(GROUNDED_ALIASES)
    predictions, batch = predict_validation_checkpoint(
        adapter, {mode: (classifier, mode) for mode in contexts}, dialogues, pinned_model_path(), BATCH_SIZE,
        cmas_aliases=v4,
    )
    conditions = {
        'baseline': (DURATION_CONTEXT, v3),
        'alias_only': (DURATION_CONTEXT, v4),
        'guided_retry_only': (GROUNDED_CONTEXT, v3),
        'combined': (GROUNDED_CONTEXT, v4),
    }
    scores = {name: score_dialogues(dialogues, predictions[context], aliases)
              for name, (context, aliases) in conditions.items()}
    if scores['baseline'] != previous['conditions']['combined']['metrics']:
        raise ValueError('As métricas da referência não foram reproduzidas')

    before, after = (list(compare_spans(dialogues, predictions[context]))
                     for context in (DURATION_CONTEXT, GROUNDED_CONTEXT))
    changes = []
    for (key, gold, old, _), (new_key, _, new, _) in zip(before, after, strict=True):
        if key != new_key or old.get('encaminhado_cmas') != new.get('encaminhado_cmas'):
            raise ValueError('O contraste precisa manter o encaminhamento dos mesmos trechos')
        if old.get('atos_cmas') == new.get('atos_cmas'):
            continue
        expected = act_set(equivalent_acts(gold.get('acts', []), v4))
        change = {'dialogue_id': key[0], 'turn_id': key[1], 'inicio': key[2], 'fim': key[3]}
        for name, prediction in (('previous', old), ('guided', new)):
            acts = prediction.get('atos_cmas')
            change[f'{name}_exact_with_equivalences_v4'] = (
                acts is not None and act_set(equivalent_acts(acts, v4)) == expected
            )
        changes.append(change)

    return {
        'validation_sha256': sha256(VALIDATION), 'prior_report_sha256': sha256(PREVIOUS),
        'protocol': protocol_hashes(CONFIG, GROUNDED_ALIASES),
        'experiment_sha256': sha256(Path(__file__)), 'checkpoint': spec,
        'validation_dialogues': len(dialogues), 'validation_questions': questions,
        'baseline_reproduced': True, 'batch_size': BATCH_SIZE, 'batch_inference': batch,
        'conditions': {name: {'context': context, 'aliases': 'v3' if aliases is v3 else 'v4',
                              'metrics': scores[name]} for name, (context, aliases) in conditions.items()},
        'changes_in_model_output': changes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('use um novo caminho para o relatório')
    try:
        write_report(args.report, audit())
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
