"""Fit the separate concept refiner using only previously opened development dialogues."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from motor.anamnese import load_aliases
from motor.cmas_concept_refinement import example_alignment, refinement_requests
from motor.data import read_jsonl, sha256, write_json, write_jsonl
from motor.experiment_pt import adapter_hashes
from motor.model import MODEL_REVISION, configure_tokenizer, pinned_model_path
from motor.pilot_pt import (
    compare_spans,
    equivalent_acts,
    read_json,
    read_segment_dialogues,
)
from motor.segment_type import assert_segment_groups_disjoint, segment_groups

ROOT = Path('artifacts/cmas-otimizacao-r6')
BASELINE = Path('artifacts/cmas-otimizacao-r4/balanced_pt/adapters/0000300_adapters.safetensors')
ALIASES = Path('configs/cmas_equivalencias_v4.json')
RECIPE = Path('configs/lora_contexto_r4.yaml')
DEV = Path('examples/classificacao_piloto')
R2 = Path('artifacts/cmas-otimizacao-r2')
R4 = Path('artifacts/cmas-otimizacao-r4')
SOURCES = (
    (DEV / 'valid_atributos_r1.jsonl', R2 / 'predicoes_passo1250_r1.json'),
    (DEV / 'valid_conceitos_r2.jsonl', R2 / 'predicoes_r2_candidato.json'),
    (DEV / 'valid_conceitos_r3.jsonl', R2 / 'predicoes_r3_candidato.json'),
    (DEV / 'valid_contexto_r4.jsonl', R4 / 'predicoes_candidato.json'),
    (DEV / 'valid_contexto_r5.jsonl', R4 / 'predicoes_r5_escopo_corrigido.json'),
)
STEPS = 120
BATCH = 2
MAX_TOKENS = 400
SEED = 608


def split_groups(rows):
    groups = sorted({row['contrast_group'] for row in rows.values()})
    groups.sort(key=lambda group: hashlib.sha256(f'{SEED}:{group}'.encode()).hexdigest())
    model_valid = set(groups[:5])
    return {identifier: ('valid' if data['contrast_group'] in model_valid else 'train')
            for identifier, data in rows.items()}


def examples(aliases):
    for reference, predicted in SOURCES:
        gold = read_segment_dialogues(reference, allow_inconclusive=True)
        observed = read_json(predicted)
        if observed.get('reference_sha256', observed.get('validation_sha256')) != sha256(reference):
            raise ValueError(f'As predições não correspondem à referência: {predicted}')
        predictions = observed['predictions']
        by_id = {row['dialogue_id']: row for row in gold}
        split = split_groups(by_id)
        expected = {key: equivalent_acts(annotation['acts'], aliases)
                    for key, annotation, _, _ in compare_spans(gold, predictions)
                    if annotation and annotation.get('acts')}
        for (d, i, j), key, messages in refinement_requests(predictions):
            actual = predictions[d]['turns'][i]['trechos'][j]['atos_cmas']
            targets = example_alignment(equivalent_acts(actual, aliases), expected.get(key, []))
            if targets is None:
                continue
            wrong = any((a['slot'], a['value']) != tuple(t) for a, t in zip(actual, targets, strict=True))
            answer = {'role': 'assistant', 'content': json.dumps(targets, ensure_ascii=False)}
            yield split[key[0]], key, messages + [answer], wrong, len(targets) > 1


def prepare(output, model_path):
    import yaml
    from transformers import AutoTokenizer

    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
    samples = {'train': [], 'valid': []}
    dialogues = [row for reference, _ in SOURCES
                 for row in read_segment_dialogues(reference, allow_inconclusive=True)]
    groups = segment_groups(dialogues)
    for split, key, messages, wrong, multi in examples(load_aliases(ALIASES)):
        if len(tokenizer.apply_chat_template(messages, return_dict=False)) <= MAX_TOKENS:
            samples[split].append((messages, key, wrong, multi))
    rng = random.Random(SEED)
    for sample in samples.values():
        rng.shuffle(sample)
    if len(samples['train']) < STEPS * BATCH or len(samples['valid']) < 40:
        raise ValueError('Partições de treino e validação insuficientes')
    output.mkdir(parents=True, exist_ok=False)
    data = output / 'supervised'
    data.mkdir()
    assets = {}
    for name, sample in samples.items():
        path = data / (name + '.jsonl')
        write_jsonl(path, [{'messages': messages} for messages, _, _, _ in sample])
        assets[name] = {'sha256': sha256(path), 'examples': len(sample),
                        'with_correction': sum(wrong for _, _, wrong, _ in sample),
                        'with_multiple_acts': sum(multi for _, _, _, multi in sample),
                        'dialogues': sorted({key[0] for _, key, _, _ in sample})}
    partitions = [segment_groups([row for row in dialogues if row['dialogue_id'] in asset['dialogues']])
                  for asset in assets.values()]
    assert_segment_groups_disjoint(*partitions)
    write_json(output / 'training_groups.json', groups)
    write_json(output / 'entradas.json', {
        'sources': {str(path): sha256(path) for pair in SOURCES for path in pair},
        'v4_sha256': sha256(ALIASES), 'model_revision': MODEL_REVISION,
        'training_groups_sha256': sha256(output / 'training_groups.json'),
        'resume_weights': adapter_hashes(BASELINE.parent, BASELINE.name),
        'seed': SEED, 'sequence_limit': MAX_TOKENS, 'data': assets,
    })
    config = yaml.safe_load(RECIPE.read_text())
    config.pop('train_examples')
    config.update(seed=SEED, iters=STEPS, batch_size=BATCH, max_seq_length=MAX_TOKENS, val_batches=8,
                  save_every=60, steps_per_eval=60, steps_per_report=15, learning_rate=0.00006,
                  lr_schedule={'name': 'cosine_decay', 'warmup': 10, 'arguments': [0.00006, 110, 0.000002]},
                  resume_adapter_file=str(BASELINE), model=model_path, data=str(data),
                  adapter_path=str(output / 'adapters'))
    (output / 'runtime.yaml').write_text(yaml.safe_dump(config))
    print('Amostras', {key: len(values) for key, values in samples.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'refinador')
    args = parser.parse_args()
    run = args.output
    prepare(run, pinned_model_path())
    clock = time.monotonic()
    command = [sys.executable, '-u', '-m', 'motor.train', '--worker', str(run / 'runtime.yaml'),
               '--evidence', str(run)]
    with (run / 'training.log').open('x') as stream:
        proc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    events_path = run / 'treinamento_metricas.jsonl'
    events = read_jsonl(events_path) if events_path.exists() else []
    phases = Counter(event['phase'] for event in events)
    final = max((event['iteration'] for event in events if event['phase'] == 'train'), default=0)
    write_json(run / 'training.json', {'iterations_completed': final, 'exit_code': proc.returncode,
                                      'phase_counts': phases, 'wall_seconds': time.monotonic()-clock,
                                      'runtime_sha256': sha256(run / 'runtime.yaml'),
                                      'inputs_sha256': sha256(run / 'entradas.json')})
    if proc.returncode != 0 or final != STEPS:
        raise RuntimeError(f'Treino incompleto. Consulte {run / "training.log"}')


if __name__ == '__main__':
    main()
