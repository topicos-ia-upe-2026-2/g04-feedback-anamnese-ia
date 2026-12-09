"""Prepare the R10 CMAS tuning mix with family- and question-level isolation."""
import argparse
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256 as digest
from pathlib import Path
from shutil import copyfile

from motor.anamnese import load_aliases, segment_limits
from motor.cmas_contextual_training import (
    LOSS_FILE,
    SEED,
    TRAIN_FILE,
    balanced_rehearsal,
    counts,
    training_rows,
)
from motor.cmas_link_training import question_key
from motor.data import read_jsonl, sha256
from motor.experiment_pt import check_group_boundaries, validate_rows
from motor.model import validate_acts
from motor.pilot_pt import (
    check_annotations,
    equivalent_acts,
    inference_dialogue,
    read_json,
    read_segment_dialogues,
)
from motor.prepare_pt import save_json, save_jsonl

DATA = Path('data/cmas-otimizacao-r10')
R9_DATA = Path('data/cmas-otimizacao-r9')
R9_ARTIFACTS = Path('artifacts/cmas-otimizacao-r9')
CHECKPOINT = R9_ARTIFACTS / 'balanced_pt/adapters/0000300_adapters.safetensors'
ALIASES = Path('configs/cmas_equivalencias_v4.json')
CONTRASTS = Path('configs/cmas_contrastes_r10.json')
RECIPE = Path('configs/lora_vinculo_r10.yaml')
LOSS = R9_DATA / LOSS_FILE
REHEARSAL = (R9_DATA / TRAIN_FILE, Path('data/cmas-otimizacao-r4') / TRAIN_FILE)
OPEN_AUDIT = R9_ARTIFACTS / 'auditoria_validacao_inedita.jsonl'
HISTORICAL_AUDIT = R9_DATA / 'auditoria.jsonl'
AUDIT = 'auditoria_r9_impares.jsonl'
SOURCE_OFFSETS = 'divergencias_limites.jsonl'
PARTITION_INDEX = 'composicao.json'
ROWS_PER_SOURCE = 100

R9_REVIEW = {
    'dev-r9-a-01-pintura': '4',
    'dev-r9-a-03-recepcao': '6',
    'dev-r9-a-05-meias': '2',
    'dev-r9-a-07-fim-de-semana': '6',
    'dev-r9-a-09-espera': '4',
    'dev-r9-a-11-van': '8',
    'dev-r9-b-01-joelho-feira': '4',
    'dev-r9-b-03-visao-turno': '8',
    'dev-r9-b-05-pintura-peito': '6',
    'dev-r9-b-07-voz-coral': '6',
    'dev-r9-b-09-cotovelo-remador': '10',
    'dev-r9-b-11-jardim-calor': '8',
}


def split_open(dialogues):
    opened, held = [], []
    for dialogue in dialogues:
        match = re.fullmatch(r'dev-r9-[ab]-(\d{2})-.+', dialogue['dialogue_id'])
        if match is None:
            raise ValueError(f"Identificador fora dos blocos R9: {dialogue['dialogue_id']}")
        (opened if int(match[1]) % 2 else held).append(dialogue)
    if {row['contrast_group'] for row in opened} & {row['contrast_group'] for row in held}:
        raise ValueError('A mesma família cruza o corte ímpar/par da R9')
    return opened, held


def unique_families(rows, *, blocked_groups=(), excluded_text=()):
    seen_groups = set(blocked_groups)
    seen_text = {question_key(text) for text in excluded_text}
    for row in rows:
        key = question_key(row['text'])
        if row['group_id'] not in seen_groups and key not in seen_text:
            seen_groups.add(row['group_id'])
            seen_text.add(key)
            yield row


def contrast_rows(path, aliases):
    for category, name, text, prior, labels in read_json(path):
        family = f'contraste-r10-{name}'
        history = [{'speaker': speaker, 'text': excerpt} for speaker, excerpt in prior]
        acts = [{'slot': slot, 'value': value, 'attributes': attrs} for slot, value, attrs in labels]
        validate_acts(acts)
        yield {'dialogue_id': family, 'group_id': family, 'uid': '1', 'language': 'pt',
               'text': text, 'history': history, 'acts': equivalent_acts(acts, aliases),
               'contrast_type': category}


def held_questions(dialogues, aliases):
    rows = list(training_rows(dialogues, aliases, student_scope=True))
    texts = {row['text'] for row in rows}
    for dialogue in dialogues:
        for turn in inference_dialogue(dialogue)['turns']:
            if turn['speaker'] == 'student':
                texts.add(turn['text'])
                texts.update(turn['text'][start:end] for start, end in segment_limits(turn, student_scope=True))
    return rows, texts


def gold_source_offsets(dialogues, rows):
    turns = {(dialogue['dialogue_id'], turn['id']): turn
             for dialogue in dialogues for turn in inference_dialogue(dialogue)['turns']}
    for row in rows:
        turn_id, start, end = row['uid'].rsplit(':', 2)
        gold = int(start), int(end)
        source = [span for span in segment_limits(turns[row['dialogue_id'], turn_id], student_scope=True)
                  if span[0] < gold[1] and gold[0] < span[1]]
        if source != [gold]:
            yield {'dialogue_id': row['dialogue_id'], 'turn_id': turn_id,
                   'gold': list(gold), 'source': [list(span) for span in source]}


def audited_targets(audits):
    return {(row['dialogue_id'], f"{row['turn_id']}:{row['inicio']}:{row['fim']}")
            for row in audits if row['gold'] or row['classificacao_preliminar']}


def reviewed_rows(opened, historical, aliases, audit, rng):
    for row in training_rows(opened, aliases, student_scope=True):
        if row['uid'].rsplit(':', 2)[0] == R9_REVIEW[row['dialogue_id']]:
            yield row
    audited = audited_targets(audit)
    for dialogues in historical.values():
        rows = list(training_rows(dialogues, aliases, student_scope=True))
        rng.shuffle(rows)
        families = defaultdict(list)
        for row in rows:
            families[row['group_id']].append(row)
        for i, family in enumerate(families.values()):
            family.sort(key=lambda row: (
                (bool(row['acts']) if i % 6 == 0 else not row['acts']),
                (row['dialogue_id'], row['uid']) not in audited,
                not any(act['attributes'] for act in row['acts']),
            ))
            yield from family


def prepare(output):
    rng = random.Random(SEED)
    aliases = load_aliases(ALIASES)
    opened_paths = [R9_ARTIFACTS / f'referencia-{block}.jsonl' for block in 'ab']
    historical_paths = {n: Path(f'examples/classificacao_piloto/valid_contexto_r{n}.jsonl')
                        for n in (8, 7, 6, 5)}
    references = {path: read_segment_dialogues(path, allow_inconclusive=True)
                  for path in (*opened_paths, *historical_paths.values())}
    for dialogues in references.values():
        check_annotations(dialogues)
    opened, held = split_open([row for path in opened_paths for row in references[path]])
    historical = {n: references[path] for n, path in historical_paths.items()}
    opened_ids = {row['dialogue_id'] for row in opened}
    audit = [row for row in read_jsonl(OPEN_AUDIT) if row['dialogue_id'] in opened_ids]
    held_rows, held_text = held_questions(held, aliases)
    loss = validate_rows(LOSS)
    blocked_groups = {row['contrast_group'] for row in held} | {row['group_id'] for row in loss}
    excluded_text = [*held_text, *(row['text'] for row in loss)]

    contrasts = list(contrast_rows(CONTRASTS, aliases))
    if (len(contrasts) != ROWS_PER_SOURCE
            or len(list(unique_families(contrasts, blocked_groups=blocked_groups,
                                        excluded_text=excluded_text))) != ROWS_PER_SOURCE):
        raise ValueError('Os contrastes R10 precisam ter 100 perguntas e famílias independentes')
    blocked_groups.update(row['group_id'] for row in contrasts)
    excluded_text.extend(row['text'] for row in contrasts)

    reviews = list(unique_families(
        reviewed_rows(opened, historical, aliases, read_jsonl(HISTORICAL_AUDIT), rng),
        blocked_groups=blocked_groups, excluded_text=excluded_text,
    ))[:ROWS_PER_SOURCE]
    if len(reviews) != ROWS_PER_SOURCE or {row['dialogue_id'] for row in reviews if row['dialogue_id'] in opened_ids} != opened_ids:
        raise ValueError('Os exemplos revisados precisam representar as 12 famílias ímpares da R9 e totalizar 100')
    blocked_groups.update(row['group_id'] for row in reviews)
    excluded_text.extend(row['text'] for row in reviews)

    candidates = [row for path in REHEARSAL for row in validate_rows(path)]
    balanced = balanced_rehearsal(candidates, sum(row['language'] == 'pt' for row in candidates), rng)
    rehearsal = list(unique_families(balanced, blocked_groups=blocked_groups,
                                    excluded_text=excluded_text))[:ROWS_PER_SOURCE]
    if len(rehearsal) != ROWS_PER_SOURCE:
        raise ValueError('Os treinos anteriores têm menos de 100 famílias de revisão elegíveis')
    check_group_boundaries(reviewed=reviews, contrasts=contrasts, rehearsal=rehearsal,
                           held=held_rows, loss=loss)
    train = reviews + contrasts + rehearsal
    rng.shuffle(train)

    (output / 'balanced_pt').mkdir(parents=True, exist_ok=False)
    save_jsonl(output / TRAIN_FILE, [{key: value for key, value in row.items() if key != 'contrast_type'}
                                    for row in train])
    copyfile(LOSS, output / LOSS_FILE)
    save_jsonl(output / AUDIT, audit)
    native = [*opened, *(row for dialogues in historical.values() for row in dialogues)]
    offsets = list(gold_source_offsets(native, reviews))
    save_jsonl(output / SOURCE_OFFSETS, offsets)
    partitions = {'reviewed': reviews, 'contrast': contrasts, 'rehearsal': rehearsal}
    save_json(output / PARTITION_INDEX, {
        name: [[row['dialogue_id'], row['uid']] for row in rows] for name, rows in partitions.items()
    })
    validate_rows(output / TRAIN_FILE)
    manifest = {
        'status': 'desenvolvimento', 'seed': SEED,
        'sources': {str(path): sha256(path) for path in (*references, OPEN_AUDIT, HISTORICAL_AUDIT, *REHEARSAL, LOSS)},
        'aliases_sha256': sha256(ALIASES), 'contrasts_sha256': sha256(CONTRASTS),
        'recipe_sha256': sha256(RECIPE), 'initial_weights_sha256': sha256(CHECKPOINT),
        'training': counts(train), 'loss': counts(loss),
        **{name: counts(rows) for name, rows in partitions.items()},
        'reviewed_rounds': dict(Counter(re.match(r'dev-(r\d+)-', row['dialogue_id'])[1] for row in reviews)),
        'contrast_types': dict(Counter(row['contrast_type'] for row in contrasts)),
        'held': {
            'groups': sorted({row['contrast_group'] for row in held}),
            'questions': len(held_rows),
            'text_sha256': sorted({digest(question_key(text).encode('utf-8')).hexdigest() for text in held_text}),
        },
        'open_r9_audit': {'spans': len(audit), 'classes': dict(Counter(
            label for row in audit for label in row['classificacao_preliminar']))},
        'gold_source_offset_differences': len(offsets),
        'files': {name: {'sha256': sha256(output / name)}
                  for name in (TRAIN_FILE, LOSS_FILE, AUDIT, SOURCE_OFFSETS, PARTITION_INDEX)},
    }
    save_json(output / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    manifest = prepare(parser.parse_args().output)
    print(f"Treino R10: {manifest['training']['rows']} exemplos; perda: {manifest['loss']['rows']} exemplos.")


if __name__ == '__main__':
    main()
