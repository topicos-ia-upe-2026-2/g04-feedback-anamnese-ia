"""Mede separadamente as equivalências e o contexto revisado no checkpoint bilíngue."""
import argparse
from pathlib import Path

from motor.data import CODE_ROOT, EVIDENCE, sha256
from motor.evaluate import act_set
from motor.model import pinned_model_path
from motor.pilot_pt import (
    ALIASES,
    CONFIG,
    EXAMPLES,
    check_annotations,
    compare_spans,
    load_aliases,
    load_classifier,
    predict_validation_checkpoint,
    protocol_hashes,
    read_json,
    read_segment_dialogues,
    run_spec,
    score_dialogues,
    write_report,
)

REVISED_ALIASES = ALIASES.with_name('cmas_equivalencias_v2.json')
REVISED_CONTEXT = 'mesma_fala_v2'
VALIDATION = EXAMPLES / 'valid.jsonl'
TYPE_MODEL = CODE_ROOT / 'configs/tipo_trechos_pt_v1.json'
PREVIOUS_REPORT = EVIDENCE / 'classificacao_piloto/validacao_pareada.json'
ADAPTERS = CODE_ROOT / 'artifacts/classificacao-piloto-v2/balanced_pt/adapters'
BATCH_SIZE = 8


def audit():
    previous = read_json(PREVIOUS_REPORT)
    spec = previous['selection']['balanced_pt']
    baseline_context = spec['cmas_context']
    path = ADAPTERS / spec['weights']
    if (previous['validation_sha256'] != sha256(VALIDATION)
            or previous['protocol']['aliases_sha256'] != sha256(ALIASES)
            or spec != run_spec(path, TYPE_MODEL, baseline_context)):
        raise ValueError('A validação, o dicionário original ou o modelo mudou desde a comparação pareada')
    if spec['weights'] != '0000700_adapters.safetensors' or baseline_context != 'mesma_fala':
        raise ValueError('O relatório anterior precisa selecionar o checkpoint bilíngue de 700 passos com contexto v1')

    dialogues = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(dialogues)
    classifier = load_classifier(TYPE_MODEL, dialogues)
    # Keep the original prompt order. The revised context adds its requests at the end.
    settings = {name: (classifier, name) for name in ('duas_falas', baseline_context, REVISED_CONTEXT)}
    predicted, batch = predict_validation_checkpoint(path, settings, dialogues, pinned_model_path(), BATCH_SIZE)
    original, revised = load_aliases(ALIASES), load_aliases(REVISED_ALIASES)
    conditions = {
        'baseline': (baseline_context, original),
        'equivalences_only': (baseline_context, revised),
        'context_only': (REVISED_CONTEXT, original),
        'combined': (REVISED_CONTEXT, revised),
    }
    scores = {name: score_dialogues(dialogues, predicted[context], aliases)
              for name, (context, aliases) in conditions.items()}
    recorded = previous['reports']['balanced_pt'][spec['weights']]['contexts'][baseline_context]
    if scores['baseline'] != {key: value for key, value in recorded.items() if key != 'batch_inference'}:
        raise ValueError('As métricas da referência não foram reproduzidas')

    before, after = (list(compare_spans(dialogues, predicted[context]))
                     for context in (baseline_context, REVISED_CONTEXT))
    changed = []
    for (key, gold, old, _), (revised_key, _, new, _) in zip(before, after, strict=True):
        if key != revised_key or old.get('encaminhado_cmas') != new.get('encaminhado_cmas'):
            raise ValueError('As duas regras de contexto precisam encaminhar os mesmos trechos')
        if old.get('atos_cmas') == new.get('atos_cmas'):
            continue
        wanted = act_set(gold.get('acts', []))
        changed.append({
            'dialogue_id': key[0], 'turn_id': key[1], 'inicio': key[2], 'fim': key[3],
            'previous_exact': old.get('atos_cmas') is not None and act_set(old['atos_cmas']) == wanted,
            'revised_exact': new.get('atos_cmas') is not None and act_set(new['atos_cmas']) == wanted,
        })

    return {
        'validation_sha256': sha256(VALIDATION), 'previous_report_sha256': sha256(PREVIOUS_REPORT),
        'protocol': protocol_hashes(CONFIG, REVISED_ALIASES),
        'experiment_sha256': sha256(Path(__file__)),
        'baseline_aliases_sha256': sha256(ALIASES), 'checkpoint': spec,
        'validation_dialogues': len(dialogues), 'validation_questions': questions,
        'baseline_reproduced': True, 'batch_size': BATCH_SIZE, 'batch_inference': batch,
        'conditions': {
            name: {'context': context, 'aliases': 'v1' if aliases is original else 'v2',
                   'metrics': scores[name]}
            for name, (context, aliases) in conditions.items()
        },
        'changes_in_model_output': changed,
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
