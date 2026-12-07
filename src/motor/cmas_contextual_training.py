"""Prepare supervised CMAS questions from previously opened development dialogues."""

import argparse
import random
from collections import Counter, defaultdict, deque
from pathlib import Path

from motor.anamnese import anchored_history, context_unit, load_aliases, segment_limits
from motor.data import sha256
from motor.experiment_pt import check_group_boundaries, validate_rows
from motor.pilot_pt import (
    check_annotations,
    equivalent_acts,
    inference_dialogue,
    read_segment_dialogues,
)
from motor.prepare_pt import save_json, save_jsonl

SEED = 317
TRAIN_ROWS = 600
TRAIN_FILE = 'balanced_pt/train_rows.jsonl'
LOSS_FILE = 'valid_loss_rows.jsonl'


def training_rows(dialogues, aliases, *, student_scope=False):
    for dialogue in dialogues:
        source = inference_dialogue(dialogue)
        recent = deque(maxlen=2)
        for turn, gold in zip(source['turns'], dialogue['turns'], strict=True):
            text = turn['text'] or ''
            boundaries = segment_limits(turn, student_scope=student_scope)
            for annotation in gold['trechos']:
                if 'acts' not in annotation or turn['speaker'] != 'student':
                    continue
                start, end = annotation['inicio'], annotation['fim']
                target = context_unit({**turn, 'text': text[start:end]})
                if target is None:
                    continue
                prior = (context_unit({**turn, 'text': text[left:right]})
                         for left, right in reversed(boundaries) if right <= start)
                previous = next(prior, None)
                yield {
                    'dialogue_id': dialogue['dialogue_id'], 'group_id': dialogue['contrast_group'],
                    'uid': f'{turn["id"]}:{start}:{end}', 'language': 'pt', 'text': target['text'],
                    'history': anchored_history([item for item in recent if item is not None], previous),
                    'acts': equivalent_acts(annotation['acts'], aliases),
                }
            recent.append(context_unit(turn))


def balanced_rehearsal(source, length, rng):
    pools = defaultdict(list)
    for row in source:
        if row['language'] != 'pt':
            continue
        signature = tuple(sorted((item['slot'], tuple(sorted(item['attributes']))) for item in row['acts']))
        pools[signature].append(row)
    queues = [list(pool) for pool in pools.values()]
    for queue in queues:
        rng.shuffle(queue)
    rng.shuffle(queues)
    result = []
    while queues and len(result) < length:
        for queue in queues:
            result.append(queue.pop())
            if len(result) == length:
                return result
        queues = [queue for queue in queues if queue]
    if len(result) != length:
        raise ValueError('O conjunto anterior tem poucos exemplos de revisão')
    return result


def counts(rows):
    return {
        'rows': len(rows), 'empty': sum(not row['acts'] for row in rows),
        'multiact': sum(len(row['acts']) > 1 for row in rows),
        'slots': dict(Counter(act['slot'] for row in rows for act in row['acts'])),
        'attributes': dict(Counter(attr for row in rows for act in row['acts'] for attr in act['attributes'])),
    }


def prepare(args):
    aliases = load_aliases(args.aliases)
    native = []
    for path in args.source:
        dialogues = read_segment_dialogues(path, allow_inconclusive=True)
        check_annotations(dialogues)
        native.extend(training_rows(dialogues, aliases))
    if not 0 < len(native) < TRAIN_ROWS:
        raise ValueError('A amostra nativa precisa deixar espaço para a revisão do treino anterior')
    rehearsal = validate_rows(args.rehearsal)
    loss = validate_rows(args.loss)
    rng = random.Random(SEED)
    old = balanced_rehearsal(rehearsal, TRAIN_ROWS - len(native), rng)
    check_group_boundaries(native=native, old=old, loss=loss)
    train = [*native, *old]
    rng.shuffle(train)
    args.output.mkdir(parents=True, exist_ok=False)
    save_jsonl(args.output / TRAIN_FILE, train)
    save_jsonl(args.output / LOSS_FILE, loss)
    validate_rows(args.output / TRAIN_FILE)
    manifest = {
        'status': 'desenvolvimento', 'seed': SEED,
        'native_sources': {str(path): sha256(path) for path in args.source},
        'rehearsal_sha256': sha256(args.rehearsal), 'aliases_sha256': sha256(args.aliases),
        'recipe_sha256': sha256(args.recipe), 'native': counts(native), 'rehearsal': counts(old),
        'training': counts(train), 'loss': counts(loss),
        'files': {path: {'sha256': sha256(args.output / path)} for path in (TRAIN_FILE, LOSS_FILE)},
    }
    save_json(args.output / 'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, nargs='+', required=True)
    for key in ('aliases', 'rehearsal', 'loss', 'recipe', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    manifest = prepare(parser.parse_args(argv))
    print(f"{manifest['training']['rows']} exemplos, {manifest['native']['rows']} nativos")


if __name__ == '__main__':
    main()
