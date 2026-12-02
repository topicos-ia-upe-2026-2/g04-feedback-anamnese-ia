"""Compara a reformulação da duração e a equivalência de itch na validação brasileira."""
import argparse
from pathlib import Path

from motor.anamnese import DURATION_ALIASES, DURATION_CONTEXT, load_aliases
from motor.cmas_ablation import (
    ADAPTERS,
    BATCH_SIZE,
    REVISED_ALIASES,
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

PREVIOUS = EVIDENCE / 'classificacao_piloto/ablacao_bilingue_700_v2.json'


def audit():
    previous = read_json(PREVIOUS)
    spec = previous['checkpoint']
    adapter = ADAPTERS / spec['weights']
    if (previous['validation_sha256'] != sha256(VALIDATION)
            or previous['protocol']['aliases_sha256'] != sha256(REVISED_ALIASES)
            or spec != run_spec(adapter, TYPE_MODEL, spec['cmas_context'])):
        raise ValueError('O checkpoint, as equivalências v2 ou a validação mudaram desde a ablação')

    dialogues = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(dialogues)
    classifier = load_classifier(TYPE_MODEL, dialogues)
    contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT)
    settings = {mode: (classifier, mode) for mode in contexts}
    v2 = load_aliases(REVISED_ALIASES)
    v3 = load_aliases(DURATION_ALIASES)
    predictions, batch = predict_validation_checkpoint(
        adapter, settings, dialogues, pinned_model_path(), BATCH_SIZE, cmas_aliases=v2,
    )
    conditions = {
        'baseline': (REVISED_CONTEXT, v2),
        'alias_only': (REVISED_CONTEXT, v3),
        'rewrite_only': (DURATION_CONTEXT, v2),
        'combined': (DURATION_CONTEXT, v3),
    }
    scores = {name: score_dialogues(dialogues, predictions[context], aliases)
              for name, (context, aliases) in conditions.items()}
    if scores['baseline'] != previous['conditions']['combined']['metrics']:
        raise ValueError('As métricas da referência v2 não foram reproduzidas')

    before, after = (list(compare_spans(dialogues, predictions[context]))
                     for context in (REVISED_CONTEXT, DURATION_CONTEXT))
    changes = []
    for (key, gold, old, _), (new_key, _, new, _) in zip(before, after, strict=True):
        if key != new_key or old.get('encaminhado_cmas') != new.get('encaminhado_cmas'):
            raise ValueError('O contraste precisa manter o encaminhamento dos mesmos trechos')
        if old.get('atos_cmas') != new.get('atos_cmas'):
            seen = new.get('atos_cmas')
            changes.append({
                'dialogue_id': key[0], 'turn_id': key[1], 'inicio': key[2], 'fim': key[3],
                'exact_with_equivalences_v3': seen is not None
                and act_set(equivalent_acts(gold.get('acts', []), v3)) == act_set(equivalent_acts(seen, v3)),
            })

    return {
        'validation_sha256': sha256(VALIDATION), 'prior_report_sha256': sha256(PREVIOUS),
        'protocol': protocol_hashes(CONFIG, DURATION_ALIASES),
        'experiment_sha256': sha256(Path(__file__)), 'checkpoint': spec,
        'validation_dialogues': len(dialogues), 'validation_questions': questions,
        'baseline_reproduced': True, 'batch_size': BATCH_SIZE, 'batch_inference': batch,
        'conditions': {name: {'context': context, 'aliases': 'v2' if aliases is v2 else 'v3',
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
