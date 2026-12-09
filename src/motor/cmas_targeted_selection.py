"""Seleciona o checkpoint da rodada de atributos somente no desenvolvimento."""
import argparse
from pathlib import Path

import yaml

from motor.anamnese import load_aliases
from motor.cmas_profile import CLASSIFICATION_BASELINE
from motor.data import CODE_ROOT, sha256
from motor.experiment_pt import adapter_hashes
from motor.pilot_profiles import (
    MAX_CONCEPT_LOSS,
    MIN_ATTRIBUTE_GAIN,
    compare_systems,
    resolve_comparison,
)
from motor.pilot_pt import (
    CONFIG,
    check_annotations,
    load_classifier,
    read_json,
    read_segment_dialogues,
    write_report,
)


def exact_f1(report, metric):
    exact = report['metrics']['cmas']['exact']
    return exact[metric]['f1'] if exact else 0


def choose_targeted_checkpoint(checkpoints, baseline):
    attribute, concept = 'attribute_micro', 'slot_value_micro'
    min_attribute = exact_f1(baseline, attribute) + MIN_ATTRIBUTE_GAIN
    min_concept = exact_f1(baseline, concept) - MAX_CONCEPT_LOSS
    controls = baseline['metrics']
    eligible = []
    for step, report in checkpoints.items():
        metrics = report['metrics']
        if (all(check['passed'] for check in report['criteria'].values())
                and exact_f1(report, attribute) + 1e-12 >= min_attribute
                and exact_f1(report, concept) + 1e-12 >= min_concept
                and metrics['gate']['fp'] <= controls['gate']['fp']
                and metrics['diagnostics']['unexpected_clinical_outputs']
                <= controls['diagnostics']['unexpected_clinical_outputs']):
            eligible.append(step)
    return max(eligible, key=lambda step: (exact_f1(checkpoints[step], attribute),
                                           exact_f1(checkpoints[step], concept), -step), default=None)


def select(args):
    if args.report.exists() or args.output_profile.exists() or args.report.resolve() == args.output_profile.resolve():
        raise ValueError('Informe caminhos livres e distintos para relatório e perfil')
    if args.batch_size < 1:
        raise ValueError('O tamanho do lote precisa ser positivo')
    recipe = yaml.safe_load(args.recipe.read_text(encoding='utf-8'))
    training_file = args.run / 'training.json'
    training = read_json(training_file)
    manifest_path = args.data / 'manifest.json'
    manifest = read_json(manifest_path)
    if (training['exit_code'] != 0 or training['iterations_completed'] != recipe['iters']
            or training['examples_seen'] != recipe['train_examples']
            or training['recipe_sha256'] != sha256(args.recipe)
            or training['data_manifest_sha256'] != sha256(manifest_path)
            or training['data_sha256'] != manifest['files']['balanced_pt/train_rows.jsonl']['sha256']):
        raise ValueError('O treino precisa estar completo e corresponder à receita e ao manifesto')
    if manifest['development_sha256'] != sha256(args.validation):
        raise ValueError('A seleção deve usar a validação registrada antes do treino')
    controls, shared, _, protocol = resolve_comparison(args)
    if training['model_revision'] != protocol['model_revision']:
        raise ValueError('O treino usa uma revisão diferente do modelo base')
    protocol['source_sha256'][Path(__file__).name] = sha256(Path(__file__))
    rows = read_segment_dialogues(args.validation, allow_inconclusive=True)
    questions = check_annotations(rows)
    classifier = load_classifier(shared['type_model'], rows)
    steps = list(range(recipe['save_every'], recipe['iters'] + 1, recipe['save_every']))
    weights = {step: (args.run / 'adapters' / f'{step:07d}_adapters.safetensors').resolve() for step in steps}
    provenances = {step: {'weights': path.relative_to(CODE_ROOT).as_posix(),
                          'adapter_hashes': adapter_hashes(path.parent, path.name), 'context': shared['context']}
                   for step, path in weights.items()}
    names = {step: 'candidato' if index == 0 else f'passo_{step:04d}' for index, step in enumerate(steps)}
    systems = {'bilingue_700': controls['bilingue_700'],
               **{names[step]: {**shared, 'weights': path} for step, path in weights.items()}}
    measured = compare_systems(rows, classifier, systems, load_aliases(shared['aliases']),
                               read_json(args.config)['targets'], final=False, batch_size=args.batch_size)
    reports = {step: measured['systems'][name] for step, name in names.items()}
    baseline = measured['systems']['bilingue_700']
    selected = choose_targeted_checkpoint(reports, baseline)
    if selected is not None:
        profile = read_json(args.candidate_profile)
        profile['systems']['candidate'].update(provenances[selected])
        write_report(args.output_profile, profile)
    write_report(args.report, {
        'phase': 'selecao_desenvolvimento', 'training_report_sha256': sha256(training_file),
        'validation_sha256': sha256(args.validation), 'batch_size': args.batch_size, 'protocol': protocol,
        'dialogues': len(rows), 'gold_questions': questions, 'critical': measured['critical'],
        'control': baseline, 'selected_step': selected, 'checkpoints': reports, 'profiles': provenances,
        'selected_profile_sha256': sha256(args.output_profile) if selected is not None else None,
    })
    print(f'Checkpoint admitido no desenvolvimento: {selected if selected is not None else "nenhum"}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'data', 'recipe', 'validation', 'candidate-profile', 'report', 'output-profile'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--baseline-profile', type=Path, default=CLASSIFICATION_BASELINE)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--batch-size', type=int, default=8)
    try:
        select(parser.parse_args(argv))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f'Erro: {error}\n')


if __name__ == '__main__':
    main()
