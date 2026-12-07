"""Substitui exemplos de treino por contrastes inéditos em português para o CMAS."""
import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from motor.anamnese import normalize_text
from motor.data import sha256
from motor.experiment_pt import check_group_boundaries, data_file, validate_rows
from motor.pilot_pt import read_json, read_segment_dialogues
from motor.prepare_pt import save_json, save_jsonl

TARGETS = ('when check', 'since when check', 'duration check', 'frequency check', 'location check')
PER_TARGET = 30
SEED = 317
TRAIN = 'balanced_pt/train_rows.jsonl'
LOSS = 'valid_loss_rows.jsonl'


def single_portuguese_attribute(row):
    acts = row['acts']
    if row['language'] == 'pt' and len(acts) == 1 and len(acts[0]['attributes']) == 1:
        return acts[0]['attributes'][0]
    return None


def rebalance_rows(rows, supplement):
    rng = random.Random(SEED)
    result = list(rows)
    pools = defaultdict(list)
    for index, row in enumerate(rows):
        attribute = single_portuguese_attribute(row)
        if attribute is not None and attribute not in ('duration check', 'since when check', 'frequency check'):
            pools[(row['acts'][0]['slot'], attribute)].append(index)
    for indices in pools.values():
        rng.shuffle(indices)
    removed = []
    for sample in supplement:
        if single_portuguese_attribute(sample) not in TARGETS:
            raise ValueError('Cada exemplo novo precisa ser PT-BR com um único atributo-alvo')
        if not pools:
            raise ValueError('A base não tem substituições em português suficientes')
        slot = sample['acts'][0]['slot']
        choice = max(pools, key=lambda key: (len(pools[key]), key[0] == slot, key))
        index = pools[choice].pop()
        removed.append(rows[index])
        result[index] = sample
        if not pools[choice]:
            del pools[choice]
    return result, removed


def question_keys(rows):
    return {' '.join(re.findall(r'\w+', normalize_text(text).casefold())) for text in rows}


def prepare(args):
    baseline_manifest = args.source / 'manifest.json'
    manifest = read_json(baseline_manifest)
    baseline_path = data_file(args.source, manifest, TRAIN)
    loss_path = data_file(args.source, manifest, LOSS)
    baseline, loss = validate_rows(baseline_path), validate_rows(loss_path)
    supplement = validate_rows(args.supplement)
    counts = Counter(single_portuguese_attribute(row) for row in supplement)
    if len(baseline) != 3000 or counts != dict.fromkeys(TARGETS, PER_TARGET):
        raise ValueError('A rodada exige 3.000 linhas de origem e 30 novos exemplos por atributo-alvo')
    validation = read_segment_dialogues(args.validation, allow_inconclusive=True)
    blind = read_json(args.packet)
    source_groups = lambda dialogs: [{'group_id': row['contrast_group']} for row in dialogs]
    check_group_boundaries(base=baseline, suplemento=supplement, perda=loss, desenvolvimento=source_groups(validation),
                           reservado=source_groups(blind))
    validation_questions = [turn['text'][span['inicio']:span['fim']] for row in validation for turn in row['turns']
                            for span in turn['trechos'] if 'acts' in span]
    reserved_questions = [turn['text'] for row in blind for turn in row['turns'] if turn['source_role'] == 'student']
    new_text = question_keys(row['text'] for row in supplement)
    past_text = question_keys([row['text'] for row in (*baseline, *loss)] + validation_questions + reserved_questions)
    if len(new_text) != len(supplement) or new_text & past_text:
        raise ValueError('Há perguntas repetidas no suplemento ou compartilhadas com outra partição')
    result, removed = rebalance_rows(baseline, supplement)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    save_jsonl(output / TRAIN, result)
    save_jsonl(output / LOSS, loss)
    validate_rows(output / TRAIN)
    report = {
        'status': 'desenvolvimento',
        'method': '150 substituições em português com um ato e um atributo por linha',
        'source_sha256': sha256(baseline_path), 'source_manifest_sha256': sha256(baseline_manifest),
        'supplement_sha256': sha256(args.supplement), 'development_sha256': sha256(args.validation),
        'reserved_packet_sha256': sha256(args.packet), 'recipe_sha256': sha256(args.recipe), 'seed': SEED,
        'added_attributes': dict(counts),
        'removed_attributes': dict(Counter(single_portuguese_attribute(row) for row in removed)),
        'removed_slots': dict(Counter(row['acts'][0]['slot'] for row in removed)),
        'rows': len(result), 'languages': dict(Counter(row['language'] for row in result)),
        'negative_rows': sum(not row['acts'] for row in result),
        'multiple_act_rows': sum(len(row['acts']) > 1 for row in result),
        'files': {path: {'sha256': sha256(output / path)} for path in (TRAIN, LOSS)},
    }
    save_json(output / 'manifest.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'supplement', 'validation', 'packet', 'recipe', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    try:
        report = prepare(parser.parse_args(argv))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f'Erro: {error}\n')
    print(f"Conjunto preparado com {report['rows']} linhas e {sum(report['added_attributes'].values())} substituições.")


if __name__ == '__main__':
    main()
