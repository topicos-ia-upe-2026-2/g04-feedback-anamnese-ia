"""Compara o CMAS treinado com sete trocas de duração somente na validação."""
import argparse
from pathlib import Path

from motor.anamnese import (
    ATTRIBUTE_CONTEXT,
    DURATION_CONTEXT,
    GROUNDED_CONTEXT,
    load_aliases,
)
from motor.cmas_ablation import BATCH_SIZE, REVISED_CONTEXT
from motor.cmas_profile import PROFILE, VALIDATION, load_profile
from motor.data import CODE_ROOT, EVIDENCE, read_jsonl, sha256
from motor.model import configure_tokenizer, pinned_model_path
from motor.pilot_pt import (
    CONFIG,
    candidate_ranking,
    check_annotations,
    compare_spans,
    critical_report,
    load_classifier,
    pair_metrics,
    predict_validation_checkpoint,
    read_json,
    read_segment_dialogues,
    run_spec,
    score_dialogues,
    write_report,
)

DATA = CODE_ROOT / 'data/classificacao-duracao-v1'
RUN = CODE_ROOT / 'artifacts/classificacao-duracao-v1/balanced_pt'
RECIPE = CODE_ROOT / 'configs/lora_trechos_duracao_pt.yaml'
LOWER_PROFILE = CODE_ROOT / 'configs/cmas_candidato_limiar_028.json'
RECOMMENDED_PROFILE = CODE_ROOT / 'configs/cmas_candidato_duracao_v1.json'
REFERENCE = EVIDENCE / 'classificacao_piloto/validacao_cmas_candidato_v1.json'


def extraction_f1(metrics):
    cmas = metrics['cmas']
    return tuple(cmas[mode][field]['f1'] for mode in ('exact', 'equivalent')
                 for field in ('slot_value_micro', 'attribute_micro'))


def select_checkpoints(checkpoints, control, minimum_validity):
    best = max(checkpoints, key=lambda step: (*candidate_ranking(checkpoints[step], minimum_validity), -step))
    reference = extraction_f1(control)

    def improves(metrics):
        scores = extraction_f1(metrics)
        return ((metrics['cmas']['valid_rate'] or 0) >= max(minimum_validity, control['cmas']['valid_rate'])
                and metrics['gate'] == control['gate']
                and all(score >= baseline for score, baseline in zip(scores, reference, strict=True))
                and scores != reference)

    eligible = {step: score for step, score in checkpoints.items() if improves(score)}
    recommended = max(eligible, default=None,
                      key=lambda step: (*candidate_ranking(eligible[step], minimum_validity), -step))
    return best, recommended


def duration_check(dialogues, predictions):
    def has_duration(acts):
        return any('duration check' in act['attributes'] for act in acts or [])

    rows = list(compare_spans(dialogues, predictions))
    return pair_metrics((has_duration(reference.get('acts')), has_duration(attempt.get('atos_cmas')))
                        for _, reference, attempt, _ in rows)


def training_provenance(model_path):
    import numpy as np
    from transformers import AutoTokenizer

    path = RUN / 'training.json'
    training = read_json(path)
    recipe = read_json(RUN / 'adapters/adapter_config.json')
    expected = {
        'data_sha256': sha256(DATA / 'balanced_pt/train_rows.jsonl'),
        'data_manifest_sha256': sha256(DATA / 'manifest.json'),
        'validation_sha256': sha256(DATA / 'valid_loss_rows.jsonl'),
        'recipe_sha256': sha256(RECIPE),
        'exit_code': 0,
        'iterations_completed': 1000,
    }
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError('A rodada de 1.000 passos deve estar concluída e vinculada aos dados de duração')
    # MLX-LM 0.32.2 waits to tokenize and sorts cached rows by the number of fields.
    # Each row has exactly one field, messages, so the length sort preserves the JSONL order.
    supervised = read_jsonl(RUN / 'supervised/train.jsonl')
    rows = read_jsonl(DATA / 'balanced_pt/train_rows.jsonl')
    swaps = read_jsonl(DATA / 'swaps.jsonl')
    if (training['mlx_lm_version'] != '0.32.2' or len(supervised) != len(rows)
            or any(set(row) != {'messages'} for row in supervised) or recipe['batch_size'] != 1):
        raise ValueError('O formato local difere do usado para reconstruir a ordem do treino')
    permutation = np.random.RandomState(recipe['seed']).permutation(len(rows))
    steps = {(rows[i]['dialogue_id'], rows[i]['uid']): step for step, i in enumerate(permutation, 1)}
    exposures = sorted(steps[tuple(swap['new'])] for swap in swaps)
    if len(exposures) != 7 or max(exposures) > training['iterations_completed']:
        raise ValueError('O treino deve alcançar as sete trocas')
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path, local_files_only=True))
    tokens_at = {event['iteration']: event['trained_tokens']
                 for event in read_jsonl(RUN / 'treinamento_metricas.jsonl') if event['phase'] == 'train'}
    total = 0
    for step, index in enumerate(permutation, 1):
        messages = supervised[index]['messages']
        length = len(tokenizer.apply_chat_template(messages, return_dict=False))
        offset = len(tokenizer.apply_chat_template(
            messages[:-1], add_generation_prompt=True, return_dict=False,
        ))
        total += length - offset + 1
        if step in tokens_at and total != tokens_at[step]:
            raise ValueError(f'A contagem de tokens do passo {step} diverge da ordem reconstruída')
    return {'training_sha256': sha256(path), 'training': training,
            'swap_sha256': sha256(DATA / 'swaps.jsonl'), 'reconstructed_swap_steps': exposures,
            'training_token_reports_verified': len(tokens_at)}


def compare():
    model = pinned_model_path()
    training = training_provenance(model)
    reference = read_json(REFERENCE)
    if reference['validation_sha256'] != sha256(VALIDATION) or reference['profile_sha256'] != sha256(PROFILE):
        raise ValueError('O perfil e a validação do candidato atual precisam corresponder ao relatório original')
    current = load_profile(PROFILE)
    lower = load_profile(LOWER_PROFILE)
    if any(current[name] != lower[name] for name in ('context', 'aliases', 'weights')):
        raise ValueError('A variante de limiar precisa manter o checkpoint, o contexto e o dicionário do candidato')
    if read_json(lower['type_model']) != dict(read_json(current['type_model']), threshold=.28):
        raise ValueError('A variante do classificador deve diferir apenas no limiar de 0,28')
    rows = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(rows)
    classifiers = {name: load_classifier(spec['type_model'], rows)
                   for name, spec in (('current', current), ('lower', lower))}
    aliases = load_aliases(current['aliases'])
    mode = current['context']
    contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT,
                GROUNDED_CONTEXT, ATTRIBUTE_CONTEXT, mode)
    # Keep the former batch order so its metrics can be reproduced.
    settings = {context: (classifiers['current'], context) for context in contexts}
    settings['lower_threshold'] = classifiers['lower'], mode
    predictions, batch = predict_validation_checkpoint(
        current['weights'], settings, rows, model, BATCH_SIZE, cmas_aliases=aliases,
    )

    def routed(prediction):
        return {key for key, _, attempt, _ in compare_spans(rows, prediction) if attempt.get('encaminhado_cmas')}

    baseline_routes = routed(predictions[mode])
    baseline = score_dialogues(rows, predictions[mode], aliases)
    lower_baseline = score_dialogues(rows, predictions['lower_threshold'], aliases)
    if (baseline != reference['systems']['candidate']['metrics']
            or routed(predictions['lower_threshold']) != baseline_routes
            or baseline['cmas'] != lower_baseline['cmas']):
        raise ValueError('O candidato atual ou o controle de 0,28 não reproduziu o resultado esperado')

    def recorded(prediction, metrics, weights, profile, batch_summary):
        return {'metrics': metrics, 'duration_label': duration_check(rows, prediction),
                'batch_inference': batch_summary, 'spec': run_spec(weights, profile['type_model'], mode)}

    old = recorded(predictions[mode], baseline, current['weights'], current, batch)
    control = recorded(predictions['lower_threshold'], lower_baseline, lower['weights'], lower, batch)
    old['duration_label_without_repairs'] = duration_check(rows, predictions['duas_falas'])
    control['duration_label_without_repairs'] = old['duration_label_without_repairs']
    print('Candidato atual e controle de limiar conferidos.', flush=True)
    checkpoints, weights = {}, {}
    for step in range(100, 1001, 100):
        path = RUN / 'adapters' / f'{step:07d}_adapters.safetensors'
        weights[step] = path
        settings = {context: (classifiers['lower'], context) for context in contexts}
        preds, inference = predict_validation_checkpoint(
            path, settings, rows, model, BATCH_SIZE, cmas_aliases=aliases,
        )
        if routed(preds[mode]) != baseline_routes:
            raise ValueError(f'O passo {step} alterou as perguntas encaminhadas')
        score = score_dialogues(rows, preds[mode], aliases)
        checkpoints[step] = recorded(preds[mode], score, path, lower, inference)
        checkpoints[step]['duration_label_without_repairs'] = duration_check(rows, preds['duas_falas'])
        print(f'Validação concluída no passo {step}.', flush=True)

    minimum = read_json(CONFIG)['targets']['valid_cmas']
    best, recommended = select_checkpoints(
        {step: result['metrics'] for step, result in checkpoints.items()}, lower_baseline, minimum,
    )
    profile = read_json(LOWER_PROFILE)
    profile['systems']['candidate'] = {
        **profile['systems']['candidate'],
        'weights': str(weights[best].relative_to(CODE_ROOT)),
        'adapter_hashes': checkpoints[best]['spec']['adapter_hashes'],
    }
    result = {
        'validation_sha256': sha256(VALIDATION), 'validation_dialogues': len(rows),
        'validation_questions': questions, 'baseline_report_sha256': sha256(REFERENCE),
        'current_profile_sha256': sha256(PROFILE), 'lower_threshold_profile_sha256': sha256(LOWER_PROFILE),
        'aliases_sha256': sha256(lower['aliases']), 'experiment_sha256': sha256(Path(__file__)),
        'training': training, 'same_routed_spans': True, 'baseline_reproduced': True,
        'critical': {name: critical_report(clf) for name, clf in classifiers.items()},
        'baseline': old, 'threshold_only': control, 'checkpoints': checkpoints,
        'best_new_step': best, 'recommended_new_step': recommended, 'new_profile': profile,
        'selection_policy': ('Seleciona melhor passo novo por validade, F1 exato de atributo e conceito. '
                             'Só recomenda a troca de pesos se houver ganho sem regressão nas quatro '
                             'métricas de extração, validade e gate.'),
    }
    if recommended is not None:
        result['recommended_profile'] = {
            **profile, 'systems': {**profile['systems'], 'candidate': {
                **profile['systems']['candidate'],
                'weights': str(weights[recommended].relative_to(CODE_ROOT)),
                'adapter_hashes': checkpoints[recommended]['spec']['adapter_hashes'],
            }},
        }
    else:
        result['recommended_profile'] = read_json(LOWER_PROFILE)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--new-profile', type=Path, default=RECOMMENDED_PROFILE)
    args = parser.parse_args(argv)
    if args.report.exists() or args.new_profile.exists() or args.report.resolve() == args.new_profile.resolve():
        parser.error('Informe dois caminhos novos e distintos')
    try:
        report = compare()
        write_report(args.report, report)
        write_report(args.new_profile, report['new_profile'])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
