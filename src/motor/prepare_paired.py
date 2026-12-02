"""Prepara o mesmo conjunto de trechos do MediTOD para os dois ajustes LoRA."""
import argparse
import fcntl
from pathlib import Path

from motor.data import CODE_ROOT, read_jsonl, sha256, supervised
from motor.model import configure_tokenizer, pinned_model_path
from motor.prepare_pt import (
    balanced_sample,
    load_source,
    local_output,
    row_key,
    save_json,
    save_jsonl,
    segment_training_rows,
    shuffled_rows,
    split_validation,
    stats,
    translate_locally,
    translated_row,
    translation_issues,
    translation_requests,
    translations_from_file,
    validated_source,
)
from motor.segments import split_segments

RECIPE = CODE_ROOT / 'configs/lora_trechos_pt.yaml'
SIZE, SEED = 1000, 42


def training_size(tokenizer, row):
    return len(tokenizer.apply_chat_template(supervised(row)['messages'], return_dict=False))


def paired_data(tokenizer, max_length):
    prepared, dialogues, hashes = load_source()
    clean, turns, contexts, _ = validated_source(prepared, dialogues)
    eligible, excluded = segment_training_rows(clean['train'])
    short = [row for row in eligible if training_size(tokenizer, row) <= max_length]
    english = balanced_sample(short, SIZE, SEED)
    loss, _ = split_validation(clean['valid'], SEED)
    loss = [row for row in shuffled_rows(segment_training_rows(loss)[0], SEED)
            if training_size(tokenizer, row) <= max_length][:32]
    if len(loss) != 32:
        raise ValueError('A validação de perda requer 32 exemplos alinhados')
    translated = set()
    for positive in (True, False):
        rows = shuffled_rows([row for row in english if bool(row['acts']) == positive], SEED + 1)
        translated.update(map(row_key, rows[:len(rows) // 2]))
    if len(translated) != SIZE // 2:
        raise ValueError('O corpus bilíngue requer metade dos exemplos em português')
    requests = translation_requests([row for row in english if row_key(row) in translated], turns, contexts)
    metadata = {'seed': SEED, 'source_sha256': hashes, 'recipe_sha256': sha256(RECIPE),
                'unmatched_source_train_turns': excluded,
                'train_turns_over_length': len(eligible) - len(short)}
    return english, loss, translated, contexts, requests, metadata


def write_dataset(output, variant, train, loss, metadata):
    manifest = output / 'manifest.json'
    if manifest.exists():
        raise ValueError(f'Conjunto congelado: {output.name}')
    files = {}
    for filename, rows in ((f'{variant}/train_rows.jsonl', train), ('valid_loss_rows.jsonl', loss)):
        path = output / filename
        save_jsonl(path, rows)
        files[filename] = dict(stats(rows), sha256=sha256(path))
    save_json(manifest, {**metadata, 'files': files})


def review_translation(requests, translations, train, targets, reviewed):
    """Queue all detected changes plus a deterministic coverage sample of CMAS labels."""
    by_key = {row_key(row): row for row in train if row_key(row) in targets}
    review = {}
    covered = set()
    for req in requests:
        key = row_key(req)
        row, text = by_key.get(key), translations.get(key)
        reasons = ['traducao_ausente'] if text is None else translation_issues(req['source_text'], text)
        acts = row['acts'] if row else []
        if row is not None and text is not None and len(split_segments(text)) != 1:
            reasons.append('alinhamento_trecho')
        features = {('slot', act['slot']) for act in acts}
        features.update(('attribute', attr) for act in acts for attr in act['attributes'])
        if not acts and row is not None:
            features.add(('shape', 'sem_investigacao'))
        if len(acts) > 1:
            features.add(('shape', 'multiplos_atos'))
        if features - covered:
            reasons.append('amostra_de_conceitos_e_atributos')
            covered.update(features)
        if reasons:
            review[key] = {**req, 'translation': text, 'acts': acts, 'motivos': reasons,
                           'revisada': key in reviewed}
    return review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'translate', 'build'))
    parser.add_argument('--output', required=True)
    parser.add_argument('--reuse', type=Path, help='Cache anterior, aproveitado apenas com ID e hash iguais')
    parser.add_argument('--reviewed', type=Path, help='JSONL das traduções conferidas')
    parser.add_argument('--model-path', type=Path, help='Modelo local para a tradução')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(argv)
    try:
        output = local_output(args.output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / '.prepare.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
                raise ValueError('Use tamanho de lote e limite positivos')
            import yaml
            from transformers import AutoTokenizer

            tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(pinned_model_path()))
            max_length = yaml.safe_load(RECIPE.read_text())['max_seq_length']
            english, loss, targets, contexts, requests, metadata = paired_data(tokenizer, max_length)
            cache = output / 'translations.jsonl'
            reused = output / 'translations_reused.jsonl'
            request_file = output / 'translation_requests.jsonl'
            if args.command == 'plan':
                if (output / 'ingles/manifest.json').exists():
                    raise ValueError('Conjunto inglês já congelado. Use uma nova pasta para alterar a preparação.')
                save_jsonl(request_file, requests)
                write_dataset(output / 'ingles', 'balanced_en', english, loss, metadata)
            elif (not request_file.exists() or read_jsonl(request_file) != requests
                  or not (output / 'ingles/manifest.json').exists()):
                raise ValueError('Execute plan com o mesmo corpus antes de traduzir')
            if args.reuse:
                source = {row_key(req): req['source_sha256'] for req in requests}
                prior = [row for row in read_jsonl(args.reuse)
                         if source.get(row_key(row)) == row.get('source_sha256')]
                save_jsonl(reused, prior)
            reviewed = translations_from_file(args.reviewed, requests, confirmed=True) if args.reviewed else {}
            translations = translations_from_file(reused, requests) if reused.exists() else {}
            if args.command == 'translate':
                translate_locally(requests, cache, args.limit, str(args.model_path) if args.model_path else None,
                                  {**translations, **reviewed}, args.batch_size)
            if cache.exists():
                translations.update(translations_from_file(cache, requests))
            translations.update(reviewed)
            queue = review_translation(requests, translations, english, targets, reviewed)
            save_jsonl(output / 'translation_review.jsonl', queue.values())
            missing = len(requests) - len(translations)
            pending = sum(not row['revisada'] for row in queue.values())
            print(f'{len(requests)} traduções alinhadas por ID, {missing} ausentes e {pending} revisões pendentes.')
            if args.command == 'build':
                if missing or pending:
                    raise ValueError('Conclua a revisão das traduções para congelar a rodada bilíngue')
                # Human review may confirm a lexical warning, but the target still has to be a single span.
                if any('alinhamento_trecho' in row['motivos'] for row in queue.values()):
                    raise ValueError('Uma tradução de alvo mudou o limite do trecho')
                bilingual = [translated_row(row, contexts[row_key(row)], translations)
                             if row_key(row) in targets else row for row in english]
                over = [':'.join(row_key(row)) for row in bilingual if training_size(tokenizer, row) > max_length]
                if over:
                    save_json(output / 'translation_over_length.json', over)
                    raise ValueError('Revise as traduções acima do limite em translation_over_length.json')
                metadata['translation_review'] = {
                    'complete': True, 'review_count': len(reviewed),
                    'reviewed_sha256': sha256(args.reviewed) if args.reviewed else None,
                    'cache_sha256': {path.name: sha256(path) for path in (cache, reused) if path.exists()},
                }
                write_dataset(output / 'bilingue', 'balanced_pt', bilingual, loss, metadata)
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
