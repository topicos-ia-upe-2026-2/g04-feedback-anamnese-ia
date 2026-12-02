"""Train, freeze and evaluate the three Portuguese CMAS experiments with MLX."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from motor.data import CODE_ROOT, EVIDENCE, read_jsonl, sha256, supervised, write_jsonl
from motor.evaluate import act_set, prf, score_predictions
from motor.model import (
    MODEL_ID,
    MODEL_REVISION,
    TEMPLATE_SHA256,
    MLXExtractor,
    ModelOutputError,
    build_messages,
    configure_tokenizer,
    parse_output,
    pinned_model_path,
)
from motor.train import portable

VARIANTS = ('natural_en', 'balanced_en', 'balanced_pt')
RECIPE = CODE_ROOT / 'configs/lora_pt.yaml'
REFERENCE = CODE_ROOT / 'artifacts/lora04/melhor'
RUBRIC = CODE_ROOT / 'examples/roteiro_respiratorio.json'
HISTORICAL = CODE_ROOT / 'data/prepared/test_rows.jsonl'
ADAPTER_CONFIG = 'adapter_config.json'
ADAPTER_WEIGHTS = 'adapters.safetensors'
CHECKPOINT = re.compile(r'([0-9]+)_adapters[.]safetensors')
VALIDATION_SIZE = 160
LIMITS = {'attributes_gain': .05, 'item_loss': .02, 'false_inquiries': .15, 'validity': .99}


@dataclass
class Extractions:
    predictions: list
    states: list


def measure(rows, extractions):
    """Abstentions miss gold acts. Only attempted extractions enter the JSON denominator."""
    states = extractions.states
    predictions = extractions.predictions
    gold = [row['acts'] for row in rows]
    if len(gold) != len(states):
        raise ValueError('Gold and extraction states must have equal lengths')
    result = score_predictions(gold, predictions)
    valid = states.count('valid')
    invalid = states.count('invalid')
    attempts = valid + invalid
    negatives = sum(not acts for acts in gold)
    invented = sum(not expected and bool(actual) for expected, actual in zip(gold, predictions))
    counts = {key: Counter() for key in ('tp', 'fp', 'fn')}
    for expected, actual in zip(gold, predictions):
        g, p = act_set(expected, 'attribute'), act_set(actual or [], 'attribute')
        for key, items in (('tp', g & p), ('fp', p - g), ('fn', g - p)):
            counts[key].update(item[2] for item in items)
    attributes = sorted(set().union(*counts.values()))
    result.update(
        invalid_outputs=invalid,
        json_schema_valid_rate=valid / attempts if attempts else 0.0,
        extraction_attempts=attempts,
        abstained=states.count('abstained'),
        filtered=states.count('filtered'),
        no_inquiry_turns=negatives,
        false_inquiry_turns=invented,
        false_inquiry_rate=invented / negatives if negatives else None,
        gold_attribute_count=sum(len(act['attributes']) for acts in gold for act in acts),
        per_attribute={attr: prf(**{key: count[attr] for key, count in counts.items()})
                       for attr in attributes},
    )
    return result


def evaluate_rows(rows, extract, type_model=None):
    """Predict each turn once; reuse its extraction when measuring the classifier gate."""
    standalone = Extractions([], [])
    pipeline = Extractions([], [])
    start = time.perf_counter()
    for row in rows:
        try:
            acts = extract(row['text'], row['history'])
        except ModelOutputError:
            acts = None
        state = 'invalid' if acts is None else 'valid'
        standalone.predictions.append(acts)
        standalone.states.append(state)
        if type_model is not None:
            history = [
                {'speaker': 'student' if turn['speaker'] == 'doctor' else turn['speaker'],
                 'text': turn['text']}
                for turn in row['history']
            ]
            kind = type_model(row['text'], 'student', history)
            if kind is None:
                pipeline.predictions.append(None)
                pipeline.states.append('abstained')
            elif kind == 'pergunta':
                pipeline.predictions.append(acts)
                pipeline.states.append(state)
            else:
                pipeline.predictions.append([])
                pipeline.states.append('filtered')
    report = {'extraction': measure(rows, standalone), 'wall_seconds': time.perf_counter() - start}
    if type_model is not None:
        report['dialogue_pipeline'] = measure(rows, pipeline)
    return report


def admission(report, reference):
    key = 'dialogue_pipeline' if 'dialogue_pipeline' in report else 'extraction'
    metrics = report[key]
    return {
        key: {
            'attributes': metrics['attribute_micro']['f1'] - reference[key]['attribute_micro']['f1']
            >= LIMITS['attributes_gain'] - 1e-12,
            'item': reference[key]['slot_value_micro']['f1'] - metrics['slot_value_micro']['f1']
            <= LIMITS['item_loss'] + 1e-12,
            'false_inquiries': metrics['false_inquiry_rate'] is not None
            and metrics['false_inquiry_rate'] <= LIMITS['false_inquiries'],
            'validity': metrics['json_schema_valid_rate'] >= LIMITS['validity'],
        }
    }


def choose_checkpoint(candidates, reference):
    eligible = [candidate for candidate in candidates
                if all(all(group.values()) for group in admission(candidate['metrics'], reference).values())]

    def rank(candidate):
        report = candidate['metrics']
        scores = report.get('dialogue_pipeline', report['extraction'])
        return (-scores['attribute_micro']['f1'], -scores['slot_value_micro']['f1'],
                -scores['json_schema_valid_rate'], candidate['iteration'], candidate['variant'])

    return min(eligible, key=rank) if eligible else None


def check_group_boundaries(**partitions):
    groups = {name: {row['group_id'] for row in rows} for name, rows in partitions.items()}
    for first, second in combinations(groups, 2):
        overlap = groups[first] & groups[second]
        if overlap:
            raise ValueError(f'Grupos de diálogo compartilhados por {first}/{second}: {sorted(overlap)[:5]}')


def validate_rows(path, historical_groups=None):
    rows = read_jsonl(path)
    if not rows:
        raise ValueError(f'Conjunto vazio: {path.name}')
    ids = set()
    for row in rows:
        if historical_groups is not None:
            row.update(language='en', group_id=historical_groups[row['dialogue_id']])
        key = (row['dialogue_id'], row['uid'], row['language'])
        if key in ids or row['language'] not in ('en', 'pt'):
            raise ValueError(f'ID duplicado ou idioma desconhecido em {path.name}: {key}')
        ids.add(key)
        build_messages(row['text'], row['history'])
        parse_output(json.dumps(row['acts']))
    return rows


def select_few_shot(rows, language='pt'):
    rng = random.Random(42)
    pool = sorted((row for row in rows if row['language'] == language),
                  key=lambda row: (row['dialogue_id'], row['uid']))
    rng.shuffle(pool)
    shots = []
    for condition in (lambda row: not row['acts'],
                      lambda row: row['acts'] and not any(act['attributes'] for act in row['acts']),
                      lambda row: any(act['attributes'] for act in row['acts']),
                      lambda row: bool(row['acts'])):
        chosen = next((row for row in pool if condition(row)), None)
        if chosen is None:
            raise ValueError(f'Treino em {language} insuficiente para os quatro exemplos few-shot')
        shots.append(chosen)
        pool.remove(chosen)
    return shots


def few_shot_extractor(backend, examples):
    demonstrations = [message for row in examples for message in supervised(row)['messages'][1:]]

    def extract(text, history):
        system, user = build_messages(text, history)
        return parse_output(backend.generate_messages([system, *demonstrations, user]))

    return extract


def validation_sample(rows, size=VALIDATION_SIZE):
    # Fixed strata make attributes and negative turns visible without tuning on test rows.
    rows = sorted((row for row in rows if row['language'] == 'pt'),
                  key=lambda row: (row['dialogue_id'], row['uid']))
    if not rows:
        raise ValueError('Validação de seleção sem exemplos em português')
    random.Random(42).shuffle(rows)
    negatives = [row for row in rows if not row['acts']]
    attributes = [row for row in rows if any(act['attributes'] for act in row['acts'])]
    chosen = negatives[:size // 5] + attributes[:size // 3]
    chosen_keys = {(row['dialogue_id'], row['uid']) for row in chosen}
    chosen.extend(row for row in rows if (row['dialogue_id'], row['uid']) not in chosen_keys)
    return chosen[:size]


def write_once(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def file_hashes(directory, names):
    return {name: sha256(directory / name) for name in names}


def row_ids_digest(rows):
    identities = [(row['dialogue_id'], row['uid'], row['language']) for row in rows]
    return hashlib.sha256(json.dumps(identities, ensure_ascii=False).encode()).hexdigest()


def data_file(data, manifest, relative):
    path = data / relative
    if sha256(path) != manifest['files'][relative]['sha256']:
        raise ValueError(f'Arquivo divergente do manifesto: {relative}')
    return path


def frozen_protocol(roteiro):
    return {
        'limits': LIMITS,
        'model_revision': MODEL_REVISION,
        'template_sha256': TEMPLATE_SHA256,
        'roteiro_sha256': sha256(roteiro),
        'source_sha256': file_hashes(
            CODE_ROOT / 'motor', ['experiment_pt.py', 'evaluate.py', 'model.py', 'turn_type.py']),
    }


def training_messages(rows, tokenizer, max_length):
    messages = []
    for row in rows:
        example = supervised(row)
        length = len(tokenizer.apply_chat_template(example['messages'], return_dict=False))
        if length > max_length:
            raise ValueError(f'Turno excede {max_length} tokens ({length}): {row["dialogue_id"]}/{row["uid"]}')
        messages.append(example)
    return messages


def training_examples(row_count, budget, iterations, batch_size):
    if row_count != budget or iterations < 1 or batch_size < 1 or iterations * batch_size > budget:
        raise ValueError('Quantidade de exemplos, passos ou tamanho do lote difere do orçamento da receita')
    return iterations * batch_size


def archive_incomplete_run(run, expected_iterations):
    if not run.exists():
        return
    report = run / 'training.json'
    if report.exists():
        try:
            metadata = json.loads(report.read_text())
        except json.JSONDecodeError:
            metadata = {}
        if metadata.get('exit_code') == 0 and metadata.get('iterations_completed') == expected_iterations:
            raise FileExistsError(f'A rodada {run.name} já foi concluída')
    attempts = run.parent / 'attempts'
    attempts.mkdir(exist_ok=True)
    run.rename(attempts / (run.name + '-' + uuid4().hex))


def train(data, artifacts, variant, recipe=RECIPE):
    artifacts.mkdir(parents=True, exist_ok=True)
    with (artifacts / f'.{variant}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'A rodada {variant} já está em execução') from exc
        train_variant(data, artifacts / variant, variant, lock.fileno(), recipe)


def train_variant(data, run, variant, lock_fd, recipe=RECIPE):
    import yaml
    from transformers import AutoTokenizer

    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    train_file = data_file(data, manifest, f'{variant}/train_rows.jsonl')
    loss_file = data_file(data, manifest, 'valid_loss_rows.jsonl')
    hashes = {
        'data_sha256': sha256(train_file),
        'data_manifest_sha256': sha256(manifest_path),
        'validation_sha256': sha256(loss_file),
    }
    train_rows = validate_rows(train_file)
    loss_rows = validate_rows(loss_file)
    check_group_boundaries(train=train_rows, loss=loss_rows)
    config = yaml.safe_load(recipe.read_text())
    budget = config.pop('train_examples', 2000)
    scheduled = training_examples(len(train_rows), budget, config['iters'], config['batch_size'])
    if 'recipe_sha256' in manifest and manifest['recipe_sha256'] != sha256(recipe):
        raise ValueError('A receita difere da configuração registrada na preparação')
    archive_incomplete_run(run, config['iters'])
    model_path = pinned_model_path()
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
    messages = {name: training_messages(rows, tokenizer, config['max_seq_length'])
                for name, rows in (('train', train_rows), ('valid', loss_rows))}
    run.mkdir(parents=True, exist_ok=False)
    inputs = run / 'supervised'
    for name, rows in messages.items():
        write_jsonl(inputs / (name + '.jsonl'), rows)
    config_path = run / 'runtime.yaml'
    adapters = run / 'adapters'
    config.update(model=model_path, data=str(inputs), adapter_path=str(adapters))
    config_path.write_text(yaml.safe_dump(config))
    command = [sys.executable, '-u', '-m', 'motor.train', '--worker', str(config_path), '--evidence', str(run)]
    log_path = run / 'training.log'
    start = time.perf_counter()
    with log_path.open('x', encoding='utf-8') as log:
        process = subprocess.run(command, cwd=CODE_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 check=False, pass_fds=(lock_fd,))
    metrics_path = run / 'treinamento_metricas.jsonl'
    events = read_jsonl(metrics_path) if metrics_path.exists() else []
    training = [event for event in events if event['phase'] == 'train']
    last = training[-1] if training else {}
    completed = last.get('iteration', 0)
    write_once(run / 'training.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'variant': variant,
        'model': MODEL_ID,
        'model_revision': MODEL_REVISION,
        'model_config_sha256': sha256(Path(model_path) / 'config.json'),
        'template_sha256': TEMPLATE_SHA256,
        'recipe_sha256': sha256(recipe),
        'mlx_lm_version': importlib.metadata.version('mlx-lm'),
        **hashes,
        'source_rows_ids_sha256': row_ids_digest(train_rows),
        'wall_seconds': time.perf_counter() - start,
        'exit_code': process.returncode,
        'iterations_completed': completed,
        'batch_size': config['batch_size'],
        'examples_scheduled': scheduled,
        'examples_seen': completed * config['batch_size'],
        'example_coverage': 'amostragem de lotes sem reposição no mlx-lm',
        'trained_tokens': last.get('trained_tokens', 0),
        'log_sha256': sha256(log_path),
    })
    if process.returncode or completed != config['iters']:
        raise ValueError(f'Treino {variant} incompleto. Consulte {portable(str(log_path))}')


def adapter_hashes(directory, weights=ADAPTER_WEIGHTS):
    return file_hashes(directory, [ADAPTER_CONFIG, weights])


@contextmanager
def candidate_extractor(directory, weights, model_path):
    # MLX expects this precise adapter filename. Keep source checkpoints intact.
    with TemporaryDirectory(prefix='cmas-adapter-') as temporary:
        stage = Path(temporary)
        shutil.copyfile(directory / ADAPTER_CONFIG, stage / ADAPTER_CONFIG)
        (stage / ADAPTER_WEIGHTS).symlink_to((directory / weights).resolve(strict=True))
        yield MLXExtractor(adapter_path=str(stage), model_path=model_path)


def load_type_model(path):
    if path is None:
        return None
    from motor.turn_type import TurnTypeModel

    model = TurnTypeModel.load(path)
    if getattr(model, 'unit', 'turn') != 'turn':
        raise ValueError('A avaliação CMAS atual exige um classificador por fala')
    return model


def load_independent_rows(path, type_model):
    from motor.turn_type import (
        assert_disjoint,
        grouped_keys,
        iter_cmas_rows,
        read_dialogues,
    )

    dialogues = read_dialogues(path)
    groups = grouped_keys(dialogues)
    for fitted in type_model.fitted_groups.values():
        assert_disjoint(fitted, groups)
    rows = list(iter_cmas_rows(dialogues))
    if not rows:
        raise ValueError('O teste independente precisa de falas do estudante')
    return rows


def experiment_inputs(data, artifacts):
    manifest_path = data / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    loss_file = data_file(data, manifest, 'valid_loss_rows.jsonl')
    loss = validate_rows(loss_file)
    selection = validate_rows(data_file(data, manifest, 'valid_selection_rows.jsonl'))
    train_rows = {}
    for variant in VARIANTS:
        path = data_file(data, manifest, f'{variant}/train_rows.jsonl')
        training = json.loads((artifacts / variant / 'training.json').read_text())
        if (training['exit_code'] or training['iterations_completed'] != 2000
                or training['recipe_sha256'] != sha256(RECIPE)
                or training['data_manifest_sha256'] != sha256(manifest_path)
                or training['data_sha256'] != sha256(path)
                or training['validation_sha256'] != sha256(loss_file)):
            raise ValueError(f'Treino incompleto ou incompatível: {variant}')
        train_rows[variant] = validate_rows(path)
    train_pool = [row for rows in train_rows.values() for row in rows]
    check_group_boundaries(train=train_pool, loss=loss, selection=selection)
    return train_rows, loss, selection


def select(data, artifacts, independent, reference=REFERENCE, type_path=None, roteiro=RUBRIC):
    output = artifacts / 'selection.json'
    if output.exists():
        raise FileExistsError('A seleção já foi congelada para este experimento')
    _, _, validation = experiment_inputs(data, artifacts)
    sample = validation_sample(validation)
    protocol = frozen_protocol(roteiro)
    independent_sha256 = sha256(independent)
    type_model = load_type_model(type_path)
    load_independent_rows(independent, type_model)
    model_path = pinned_model_path()
    baseline = evaluate_rows(sample, MLXExtractor(adapter_path=str(reference), model_path=model_path), type_model)
    candidates = []
    for variant in VARIANTS:
        folder = artifacts / variant / 'adapters'
        paths = sorted(path for path in folder.glob('*_adapters.safetensors') if CHECKPOINT.fullmatch(path.name))
        if not paths:
            raise ValueError(f'Nenhum checkpoint para {variant}')
        for path in paths:
            with candidate_extractor(folder, path.name, model_path) as backend:
                report = evaluate_rows(sample, backend, type_model)
            del backend
            candidates.append({
                'variant': variant,
                'iteration': int(CHECKPOINT.fullmatch(path.name).group(1)),
                'weights': path.name,
                'adapter_sha256': adapter_hashes(folder, path.name),
                'metrics': report,
                'criteria': admission(report, baseline),
            })
    selected = choose_checkpoint(candidates, baseline)
    write_once(output, {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'protocol': protocol,
        'validation_rows_sha256': sha256(data / 'valid_selection_rows.jsonl'),
        'validation_sample_ids_sha256': row_ids_digest(sample),
        'data_manifest_sha256': sha256(data / 'manifest.json'),
        'independent_sha256': independent_sha256,
        'reference_sha256': adapter_hashes(reference),
        'type_model_sha256': sha256(type_path) if type_path is not None else None,
        'validation_reference': baseline,
        'candidates': candidates,
        'selected': selected,
    })
    winner = {key: selected[key] for key in ('variant', 'iteration')} if selected else None
    print(json.dumps({'selected': winner, 'report': portable(str(output))}, ensure_ascii=False))


def evaluate(data, artifacts, independent, reference=REFERENCE, type_path=None, roteiro=RUBRIC):
    output = artifacts / 'evaluation.json'
    if output.exists():
        raise FileExistsError('O teste já foi executado para este experimento')
    freeze = json.loads((artifacts / 'selection.json').read_text())
    chosen = freeze['selected']
    if not chosen:
        raise ValueError('Nenhum adaptador cumpriu os critérios da validação')
    if (freeze['protocol'] != frozen_protocol(roteiro)
            or freeze['data_manifest_sha256'] != sha256(data / 'manifest.json')
            or freeze['independent_sha256'] != sha256(independent)
            or freeze['reference_sha256'] != adapter_hashes(reference)
            or freeze['type_model_sha256'] != (sha256(type_path) if type_path is not None else None)):
        raise ValueError('Protocolo, dados ou modelo de referência alterados após a seleção')
    checkpoint_directory = artifacts / chosen['variant'] / 'adapters'
    if chosen['adapter_sha256'] != adapter_hashes(checkpoint_directory, chosen['weights']):
        raise ValueError('Checkpoint selecionado diverge do congelado')
    train_rows, loss, selection = experiment_inputs(data, artifacts)

    manifest = json.loads((data / 'manifest.json').read_text())
    translated_file = data_file(data, manifest, 'test_pt_rows.jsonl')
    test_rows = validate_rows(translated_file)
    gated = load_type_model(type_path)
    independent_rows = load_independent_rows(independent, gated)
    check_group_boundaries(train=[row for rows in train_rows.values() for row in rows],
                           loss=loss, selection=selection, test=test_rows, simulated=independent_rows)

    historical_manifest = json.loads((EVIDENCE / 'manifesto_dados.json').read_text())
    if sha256(HISTORICAL) != historical_manifest['processed_files'][HISTORICAL.name]:
        raise ValueError('Teste histórico em inglês diverge do manifesto da E2')
    historical = validate_rows(HISTORICAL, {row['dialogue_id']: row['group_id'] for row in test_rows})
    if {(row['dialogue_id'], row['uid']) for row in historical} != {
        (row['dialogue_id'], row['uid']) for row in test_rows
    }:
        raise ValueError('IDs do teste traduzido divergem dos IDs do teste histórico')

    shots = {'pt': select_few_shot(train_rows['balanced_pt']),
             'en': select_few_shot(train_rows['balanced_en'], language='en')}
    sets = {'historical_en': historical, 'translated_pt': test_rows, 'simulated_pt': independent_rows}
    results = {name: {} for name in sets}
    model_path = pinned_model_path()
    reference_extractor = MLXExtractor(adapter_path=str(reference), model_path=model_path)
    for name, rows in sets.items():
        results[name]['lora04'] = evaluate_rows(rows, reference_extractor, gated if name != 'historical_en' else None)
    del reference_extractor
    base = MLXExtractor(model_path=model_path)
    for name, rows in sets.items():
        language = rows[0]['language']
        results[name]['qwen_few_shot'] = evaluate_rows(
            rows, few_shot_extractor(base, shots[language]), gated if language == 'pt' else None)
    del base
    with candidate_extractor(checkpoint_directory, chosen['weights'], model_path) as backend:
        for name, rows in sets.items():
            result = results[name]
            result['selected'] = evaluate_rows(rows, backend, gated if name != 'historical_en' else None)
            result['criteria'] = admission(result['selected'], result['lora04'])
    translated_criteria = results['translated_pt']['criteria']
    write_once(output, {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'selected': {'variant': chosen['variant'], 'iteration': chosen['iteration']},
        'tested_sets_sha256': {
            'historical_en': sha256(HISTORICAL),
            'translated_pt': sha256(translated_file), 'simulated_pt': sha256(independent),
        },
        'few_shot_ids': {lang: [[row['dialogue_id'], row['uid']] for row in rows]
                         for lang, rows in shots.items()},
        'translated_criteria_met': all(all(group.values()) for group in translated_criteria.values()),
        'translation_review_complete': manifest['translation_review']['complete'],
        'simulated_reference': 'anotações provisórias; requerem revisão humana independente',
        'reports': results,
    })
    print(portable(str(output)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'select', 'evaluate'):
        child = commands.add_parser(command)
        child.add_argument('--data', type=Path, required=True)
        child.add_argument('--artifacts', type=Path, help='Padrão: src/artifacts/<nome dos dados>')
        if command != 'train':
            child.add_argument('--reference', type=Path, default=REFERENCE)
            child.add_argument('--type-model', type=Path, required=True)
            child.add_argument('--roteiro', type=Path, default=RUBRIC)
            child.add_argument('--independent', type=Path, required=True,
                               help='JSONL de diálogos completos do teste simulado')
        if command == 'train':
            child.add_argument('--variant', choices=VARIANTS, required=True)
            child.add_argument('--recipe', type=Path, default=RECIPE)
    args = parser.parse_args()
    data = args.data.resolve()
    artifacts = (args.artifacts or CODE_ROOT / 'artifacts' / data.name).resolve()
    try:
        if args.command == 'train':
            train(data, artifacts, args.variant, args.recipe)
        elif args.command == 'select':
            select(data, artifacts, args.independent, args.reference, args.type_model, args.roteiro)
        else:
            evaluate(data, artifacts, args.independent, args.reference, args.type_model, args.roteiro)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
