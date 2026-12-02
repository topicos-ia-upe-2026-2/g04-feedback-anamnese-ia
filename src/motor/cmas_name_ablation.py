"""Mede a padronização de nomes do CMAS no conjunto de validação."""
import argparse
from collections import Counter
from pathlib import Path

from motor.anamnese import (
    ATTRIBUTE_CONTEXT,
    DURATION_CONTEXT,
    GROUNDED_CONTEXT,
    canonicalize_cmas_output,
    load_aliases,
)
from motor.cmas_ablation import BATCH_SIZE, REVISED_CONTEXT
from motor.cmas_duration_training import LOWER_PROFILE
from motor.cmas_profile import VALIDATION, load_profile
from motor.data import CODE_ROOT, EVIDENCE, sha256
from motor.evaluate import act_set, canonical
from motor.model import pinned_model_path
from motor.pilot_pt import (
    check_annotations,
    compare_spans,
    equivalent_acts,
    load_classifier,
    predict_validation_checkpoint,
    read_json,
    read_segment_dialogues,
    run_spec,
    score_dialogues,
    write_report,
)

PROFILE = CODE_ROOT / 'configs/cmas_candidato_nomes_v4.json'
REFERENCE = EVIDENCE / 'classificacao_piloto/validacao_cmas_duracao_v1.json'


def compare():
    previous = read_json(REFERENCE)
    if (previous['validation_sha256'] != sha256(VALIDATION)
            or previous['lower_threshold_profile_sha256'] != sha256(LOWER_PROFILE)):
        raise ValueError('A validação e o perfil de referência devem corresponder ao relatório anterior')
    baseline, candidate = map(load_profile, (LOWER_PROFILE, PROFILE))
    if baseline['canonicalize_values'] or candidate != dict(baseline, canonicalize_values=True):
        raise ValueError('O perfil candidato deve mudar somente a padronização de nomes')
    mode = baseline['context']
    if run_spec(baseline['weights'], baseline['type_model'], mode) != previous['threshold_only']['spec']:
        raise ValueError('Os pesos e o classificador devem corresponder ao relatório anterior')

    rows = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    aliases = load_aliases(candidate['aliases'])
    classifier = load_classifier(candidate['type_model'], rows)
    contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT, GROUNDED_CONTEXT, ATTRIBUTE_CONTEXT, mode)
    predictions, batch = predict_validation_checkpoint(
        candidate['weights'], {key: (classifier, key) for key in contexts},
        rows, pinned_model_path(), BATCH_SIZE, cmas_aliases=aliases,
    )
    before = predictions[mode]
    after = [canonicalize_cmas_output(output, aliases) for output in before]
    scores = {name: score_dialogues(rows, result, aliases) for name, result in [('current', before), ('canonical', after)]}
    if scores['current'] != previous['threshold_only']['metrics']:
        raise ValueError('O perfil atual não reproduziu as métricas anteriores')

    renamings, concept_fixes, attribute_fixes = Counter(), Counter(), Counter()
    old_spans = compare_spans(rows, before)
    new_spans = compare_spans(rows, after)
    for (key, gold, old, _), (new_key, _, new, _) in zip(old_spans, new_spans, strict=True):
        if key != new_key or old.get('encaminhado_cmas') != new.get('encaminhado_cmas'):
            raise ValueError(f'A padronização alterou o encaminhamento: {key}')
        original, named = old.get('atos_cmas'), new.get('atos_cmas')
        if (original is None) != (named is None):
            raise ValueError(f'A padronização alterou a validade do CMAS: {key}')
        if original is None:
            continue
        if act_set(equivalent_acts(original, aliases)) != act_set(equivalent_acts(named, aliases)):
            raise ValueError(f'A padronização alterou atos após equivalências: {key}')
        if original != named and 'atos_cmas_brutos' not in new:
            raise ValueError(f'A padronização precisa preservar o ato original: {key}')
        expected = gold.get('acts', [])
        concepts_fixed = ((act_set(expected, 'slot_value') - act_set(original, 'slot_value'))
                          & act_set(named, 'slot_value'))
        attrs_fixed = ((act_set(expected, 'attribute') - act_set(original, 'attribute'))
                       & act_set(named, 'attribute'))
        fixed_concepts, fixed_attrs = set(), set()
        for src, dst in zip(original, named, strict=True):
            if src['value'] == dst['value']:
                continue
            name = src['slot'], src['value'], dst['value']
            renamed = src['slot'], canonical(dst['value'])
            renamings[name] += 1
            if renamed in concepts_fixed:
                fixed_concepts.add(name)
            fixed_attrs.update((name, attr) for attr in dst['attributes'] if (*renamed, attr) in attrs_fixed)
        concept_fixes.update(fixed_concepts)
        attribute_fixes.update(name for name, _ in fixed_attrs)

    if scores['current']['cmas']['equivalent'] != scores['canonical']['cmas']['equivalent']:
        raise ValueError('A padronização alterou as métricas com equivalências')
    return {
        'validation_sha256': sha256(VALIDATION), 'validation_dialogues': len(rows),
        'validation_questions': check_annotations(rows), 'reference_report_sha256': sha256(REFERENCE),
        'current_profile_sha256': sha256(LOWER_PROFILE), 'canonical_profile_sha256': sha256(PROFILE),
        'aliases_sha256': sha256(candidate['aliases']), 'experiment_sha256': sha256(Path(__file__)),
        'implementation_sha256': sha256(CODE_ROOT / 'motor/anamnese.py'),
        'batch': batch, 'same_routed_spans': True, 'same_equivalent_acts_per_span': True,
        'final_test_used': False,
        'names': [{'slot': slot, 'raw': raw, 'canonical': name, 'occurrences': count,
                   'exact_concepts_recovered': concept_fixes[slot, raw, name],
                   'exact_attributes_recovered': attribute_fixes[slot, raw, name]}
                  for (slot, raw, name), count in sorted(renamings.items())],
        'metrics': {name: {field: result[field] for field in ('macro_f1', 'coverage', 'gate', 'cmas')}
                    for name, result in scores.items()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('Use um novo caminho para o relatório')
    try:
        write_report(args.report, compare())
    except (OSError, KeyError, TypeError, RuntimeError, ValueError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
