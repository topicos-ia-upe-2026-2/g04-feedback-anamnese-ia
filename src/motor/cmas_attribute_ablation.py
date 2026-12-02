"""Mede correções de atributos explícitos nos diálogos brasileiros de validação."""
import argparse
from pathlib import Path

from motor.anamnese import (
    ATTRIBUTE_CONTEXT,
    DURATION_CONTEXT,
    GROUNDED_ALIASES,
    GROUNDED_CONTEXT,
    PRESENCE_CONTEXT,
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

PREVIOUS = EVIDENCE / 'classificacao_piloto/ablacao_conceitos_bilingue_700.json'
ATTRIBUTES_REFERENCE = PREVIOUS.with_name('ablacao_atributos_bilingue_700.json')


def audit(*, temporal_presence=False):
    previous_path = ATTRIBUTES_REFERENCE if temporal_presence else PREVIOUS
    previous_condition = 'explicit_attributes' if temporal_presence else 'combined'
    baseline_mode = ATTRIBUTE_CONTEXT if temporal_presence else GROUNDED_CONTEXT
    revised_mode = PRESENCE_CONTEXT if temporal_presence else ATTRIBUTE_CONTEXT
    revised_label = 'temporal_presence' if temporal_presence else 'explicit_attributes'
    previous = read_json(previous_path)
    spec = previous['checkpoint']
    adapter = ADAPTERS / spec['weights']
    if (previous['validation_sha256'] != sha256(VALIDATION)
            or previous['protocol']['aliases_sha256'] != sha256(GROUNDED_ALIASES)
            or spec != run_spec(adapter, TYPE_MODEL, spec['cmas_context'])):
        raise ValueError('A validação, as equivalências ou o checkpoint mudou desde a ablação de conceitos')

    dialogues = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(dialogues)
    classifier = load_classifier(TYPE_MODEL, dialogues)
    aliases = load_aliases(GROUNDED_ALIASES)
    contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT, GROUNDED_CONTEXT, ATTRIBUTE_CONTEXT)
    if temporal_presence:
        contexts += (PRESENCE_CONTEXT,)
    predictions, batch = predict_validation_checkpoint(
        adapter, {mode: (classifier, mode) for mode in contexts}, dialogues, pinned_model_path(),
        BATCH_SIZE, cmas_aliases=aliases,
    )
    baseline, revised = (predictions[mode] for mode in (baseline_mode, revised_mode))
    scores = {
        'baseline': score_dialogues(dialogues, baseline, aliases),
        revised_label: score_dialogues(dialogues, revised, aliases),
    }
    recorded = previous['conditions'][previous_condition]
    if not temporal_presence:
        recorded = recorded['metrics']
    if scores['baseline'] != recorded:
        raise ValueError('As métricas da referência não foram reproduzidas')
    if batch['unique_requests'] != previous['batch_inference']['unique_requests']:
        raise ValueError('A revisão de atributos precisa reutilizar as solicitações da referência')

    before, after = (list(compare_spans(dialogues, rows)) for rows in (baseline, revised))
    disagreements = []
    for (key, gold, old, _), (new_key, _, new, _) in zip(before, after, strict=True):
        if key != new_key or old.get('encaminhado_cmas') != new.get('encaminhado_cmas'):
            raise ValueError('O contraste precisa manter o encaminhamento dos mesmos trechos')
        old_acts, new_acts = (row.get('atos_cmas') for row in (old, new))
        if act_set(old_acts or [], 'slot_value') != act_set(new_acts or [], 'slot_value'):
            raise ValueError('A revisão de atributos mudou o conceito extraído')
        if 'acts' not in gold:
            continue

        expected = act_set(equivalent_acts(gold['acts'], aliases))
        old_match = old_acts is not None and act_set(equivalent_acts(old_acts, aliases)) == expected
        new_match = new_acts is not None and act_set(equivalent_acts(new_acts, aliases)) == expected
        if old_match and new_match:
            continue
        record = {'dialogue_id': key[0], 'turn_id': key[1], 'inicio': key[2], 'fim': key[3],
                  'previous_exact_with_equivalences': old_match, 'revised_exact_with_equivalences': new_match}
        for name, acts in (('expected', gold['acts']), ('previous', old_acts), ('revised', new_acts)):
            record[f'{name}_attribute_labels'] = sorted({label for act in acts or [] for label in act['attributes']})
        disagreements.append(record)

    return {
        'validation_sha256': sha256(VALIDATION), 'prior_report_sha256': sha256(previous_path),
        'protocol': protocol_hashes(CONFIG, GROUNDED_ALIASES),
        'experiment_sha256': sha256(Path(__file__)), 'checkpoint': spec,
        'validation_dialogues': len(dialogues), 'validation_questions': questions,
        'baseline_reproduced': True, 'batch_size': BATCH_SIZE, 'batch_inference': batch,
        'conditions': scores, 'attribute_disagreements': disagreements,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--presenca-temporal', action='store_true')
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('use um novo caminho para o relatório')
    try:
        write_report(args.report, audit(temporal_presence=args.presenca_temporal))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
