"""Congela exemplos revisados e mede os baselines de feedback em pares."""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from motor import feedback
from motor.data import sha256

PARTITIONS = {'treino': 'train', 'validacao': 'valid', 'teste': 'test'}


def verify_groups(rows):
    groups, ids = {}, set()
    for row in rows:
        dialogue, group, partition = (row[key] for key in ('dialogue_id', 'familia', 'particao'))
        if not feedback.is_text(dialogue) or not feedback.is_text(group) or partition not in PARTITIONS:
            raise ValueError('Diálogo, família ou partição inválidos')
        if dialogue in ids:
            raise ValueError(f'Diálogo repetido: {dialogue}')
        if groups.setdefault(group, partition) != partition:
            raise ValueError(f'A família {group} aparece em mais de uma partição')
        ids.add(dialogue)


def supervised(pack, target):
    decisions = {value: name for name, value in feedback.DECISOES.items()}
    assistant = {key: {'decisao': decisions[row['estado'], row['nivel']], 'falas': row['falas'],
                       'justificativa': row['justificativa']} for key, row in target.items()}
    return {'messages': [*feedback.messages_for(pack, 'hibrido'),
                         {'role': 'assistant', 'content': json.dumps(assistant, ensure_ascii=False)}]}


def frozen_inputs(manifest, *, references=None):
    root = manifest.parent
    data = feedback.read_json(manifest)
    rows = data['dialogos']
    if not rows or not data['perfis_cmas']:
        raise ValueError('O manifesto precisa de diálogos e perfis CMAS')
    verify_groups(rows)
    files = set(data['perfis_cmas'].values())
    transcripts = {}
    for row in rows:
        if row['classificacoes'].keys() != data['perfis_cmas'].keys():
            raise ValueError('Cada diálogo precisa de uma classificação para cada perfil')
        files.update((row['roteiro'], rubrica_path(data, row), *row['classificacoes'].values()))
        if references is None or row['particao'] in references:
            files.add(row['referencia'])
        for file in row['classificacoes'].values():
            classification = feedback.read_json(root / file)
            signature = tuple(
                (turn['speaker'], ' '.join(re.findall(r'\w+', (turn['text'] or '').casefold())))
                for turn in classification['turns']
            )
            if transcripts.setdefault(signature, row['particao']) != row['particao']:
                raise ValueError('Transcrição repetida entre partições')
    return data, {name: sha256(root / name) for name in sorted(files)}


def rubrica_path(data, row):
    return row.get('rubrica') or data['rubrica']


def receipt(manifest, files):
    return {'manifesto_sha256': sha256(manifest), 'arquivos_sha256': files,
            'avaliador_sha256': sha256(Path(feedback.__file__)),
            'modelo': feedback.MODEL_ID, 'revisao_modelo': feedback.MODEL_REVISION,
            'template_sha256': feedback.TEMPLATE_SHA256,
            'experimento_sha256': sha256(Path(__file__))}


def cases(manifest, data, partition):
    root = manifest.parent
    for row in data['dialogos']:
        if row['particao'] != partition:
            continue
        reference = feedback.read_json(root / row['referencia'])
        required = 2 if partition == 'teste' else 1
        reviewers = reference['revisores']
        if (not isinstance(reviewers, list) or not all(feedback.is_text(name) for name in reviewers)
                or len(set(reviewers)) < required
                or (partition == 'teste' and not feedback.is_text(reference.get('conciliacao')))):
            raise ValueError(f'Referência sem revisão exigida: {row["dialogue_id"]}')
        roteiro = feedback.read_json(root / row['roteiro'])
        rubric = feedback.read_json(root / rubrica_path(data, row))
        packs = {
            profile: feedback.build_pack(feedback.read_json(root / file), roteiro, rubric,
                                         completa=row.get('transcricao_completa', True))
            for profile, file in row['classificacoes'].items()
        }
        text_inputs = [feedback.messages_for(pack, 'texto') for pack in packs.values()]
        if (any(pack['dialogue_id'] != row['dialogue_id'] for pack in packs.values())
                or any(text != text_inputs[0] for text in text_inputs)):
            raise ValueError('Os perfis precisam partir da mesma transcrição e do mesmo roteiro')
        target = reference['avaliacao']
        for pack in packs.values():
            normalized = feedback.validate_findings(target, pack, reference=partition != 'treino')
            if any(target[key]['estado'] != item['estado'] for key, item in normalized.items()):
                raise ValueError('A referência afirma ausência em transcrição incompleta')
        yield row, packs, target


def qwk(pairs):
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum((a - b) ** 2 * count_a * count_b
                   for a, count_a in left.items() for b, count_b in right.items())
    if not expected:
        return None
    observed = sum((a - b) ** 2 for a, b in pairs)
    return 1 - len(pairs) * observed / expected


def score(rows, criteria=None):
    dimensions = feedback.DIMENSOES if criteria is None else {item['dimensao'] for item in criteria}
    pairs = {dimension: [] for dimension in sorted(dimensions)}
    references = Counter()
    critical = detected = false_critical = false_omissions = omissions = failures = partials = 0
    latencies = []
    for row in rows:
        reference, result = row[:2]
        rubric = row[2] if criteria is None else criteria
        expected_levels = feedback.dimension_scores(rubric, reference)
        predicted = result['avaliacao']
        actual_levels = feedback.dimension_scores(rubric, predicted) if predicted else {}
        failures += result['status'] == 'revisao_necessaria'
        partials += result['status'] == 'preliminar_com_revisao'
        if 'latencia_s' in result:
            latencies.append(result['latencia_s'])
        for dimension in pairs:
            gold, found = expected_levels.get(dimension), actual_levels.get(dimension)
            if gold is not None:
                references[dimension] += 1
                if found is not None:
                    pairs[dimension].append((gold, found))
        for item in rubric:
            key = item['id']
            expected = reference[key]['estado'] == 'ausente'
            actual = predicted.get(key, {}).get('estado') == 'ausente'
            omissions += actual
            false_omissions += actual and not expected
            if item['prioridade'] == 'critica':
                critical += expected
                detected += expected and actual
                false_critical += actual and not expected
    return {
        'dialogos': len(rows), 'falhas': failures, 'saidas_parciais': partials,
        'taxa_saida_utilizavel': (len(rows) - failures - partials) / len(rows) if rows else None,
        'latencia_media_s': sum(latencies) / len(latencies) if latencies else None,
        'omissoes_criticas_referencia': critical, 'omissoes_criticas_detectadas': detected,
        'recall_criticas': detected / critical if critical else None,
        'falsas_omissoes_criticas': false_critical, 'omissoes_sinalizadas': omissions,
        'falsas_omissoes': false_omissions,
        'taxa_falsas_omissoes': false_omissions / omissions if omissions else None,
        'dimensoes': {name: {'qwk': qwk(values),
                            'mae': sum(abs(a - b) for a, b in values) / len(values) if values else None,
                            'pares': len(values), 'referencias': references[name]}
                      for name, values in pairs.items()},
    }


def with_intervals(rows, draws=1000):
    metrics = score(rows)
    rng = random.Random(317)
    samples = [score(rng.choices(rows, k=len(rows))) for _ in range(draws)] if len(rows) > 1 else []
    keys = ('taxa_saida_utilizavel', 'recall_criticas', 'taxa_falsas_omissoes')
    intervals = {}
    for name in keys:
        values = sorted(run[name] for run in samples if run[name] is not None)
        if values:
            intervals[name] = [values[int((len(values) - 1) * q)] for q in (0.025, 0.975)]
    metrics['ic95_bootstrap_por_dialogo'] = intervals
    return metrics


def dump_new(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def prepare(manifest, output, profile):
    data, files = frozen_inputs(manifest, references={'treino', 'validacao'})
    if profile not in data['perfis_cmas']:
        raise ValueError('Perfil CMAS desconhecido no manifesto')
    partitions = {}
    for partition in ('treino', 'validacao'):
        partitions[partition] = [supervised(packs[profile], target)
                                 for _, packs, target in cases(manifest, data, partition)]
        if not partitions[partition]:
            raise ValueError(f'Partição sem referências revisadas: {partition}')
    output.mkdir(parents=True, exist_ok=False)
    for partition, rows in partitions.items():
        path = output / (PARTITIONS[partition] + '.jsonl')
        with path.open('x', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    dump_new(output / 'manifesto.json', {**receipt(manifest, files), 'perfil_cmas': profile,
                                        'contagens': {key: len(value) for key, value in partitions.items()},
                                        'dataset_sha256': {PARTITIONS[key]: sha256(output / (PARTITIONS[key] + '.jsonl'))
                                                           for key in partitions}})


def training_config(dataset, recipe, output):
    import yaml
    from transformers import AutoTokenizer

    from motor.data import read_jsonl
    from motor.model import configure_tokenizer, pinned_model_path

    manifest = feedback.read_json(dataset / 'manifesto.json')
    data_files = {name: dataset / (name + '.jsonl') for name in ('train', 'valid')}
    if any(sha256(path) != manifest['dataset_sha256'][name] for name, path in data_files.items()):
        raise ValueError('Dataset supervisionado difere do manifesto')
    config = yaml.safe_load(recipe.read_text())
    model_path = pinned_model_path()
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
    for name, path in data_files.items():
        for index, sample in enumerate(read_jsonl(path), start=1):
            tokens = tokenizer.apply_chat_template(sample['messages'], tokenize=True, return_dict=False)
            if len(tokens) > config['max_seq_length']:
                raise ValueError(f'{name}.jsonl linha {index} excede o limite de tokens')
    output.mkdir(parents=True, exist_ok=False)
    config.update(model=model_path, data=str(dataset.resolve()), adapter_path=str((output / 'adapters').resolve()))
    (output / 'runtime.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    dump_new(output / 'insumos.json', {
        'dataset_manifesto_sha256': sha256(dataset / 'manifesto.json'), 'receita_sha256': sha256(recipe),
        'runtime_sha256': sha256(output / 'runtime.yaml'), 'dataset_sha256': manifest['dataset_sha256'],
        'perfil_cmas': manifest['perfil_cmas'], 'modelo': feedback.MODEL_ID, 'revisao': feedback.MODEL_REVISION,
    })


def registration_for(manifest, files, profile, adapter):
    result = {**receipt(manifest, files), 'perfil_selecionado': profile, 'adaptador_sha256': None}
    if adapter:
        from motor.experiment_pt import adapter_hashes

        result['adaptador_sha256'] = adapter_hashes(adapter)
    return result


def benchmark(args):
    references = None if args.particao == 'teste' else {'validacao'}
    data, files = frozen_inputs(args.manifesto, references=references)
    registration = registration_for(args.manifesto, files, args.perfil, args.adaptador)
    if args.particao == 'teste':
        if args.registro is None or feedback.read_json(args.registro) != registration:
            raise ValueError('O teste requer insumos congelados com o comando congelar')
        if args.perfil is None:
            raise ValueError('Informe o perfil selecionado na validação antes do teste')
    selected = [args.perfil] if args.perfil else list(data['perfis_cmas'])
    if any(profile not in data['perfis_cmas'] for profile in selected):
        raise ValueError('Perfil CMAS desconhecido no manifesto')
    entries = list(cases(args.manifesto, data, args.particao))
    if not entries:
        raise ValueError('Nenhum diálogo revisado na partição solicitada')
    systems = {}
    for profile in selected:
        systems[f'regras/{profile}'] = ('regras', profile)
        systems[f'hibrido/{profile}'] = ('hibrido', profile)
    systems['texto'] = ('texto', selected[0])
    output = args.saida
    output.mkdir(parents=True, exist_ok=False)
    metrics = {}
    generate = feedback.local_generator()
    for name, (mode, profile) in systems.items():
        results = [feedback.evaluate(packs[profile], generate, verify=generate, modo=mode) for _, packs, _ in entries]
        metrics[name] = with_intervals([
            (target, result, packs[profile]['criterios']) for (_, packs, target), result in zip(entries, results)
        ])
        dump_new(output / (name.replace('/', '-') + '.json'), results)
    if args.adaptador:
        del generate
        generate = feedback.local_generator(adapter=args.adaptador)
        for profile in selected:
            results = [feedback.evaluate(packs[profile], generate, verify=generate) for _, packs, _ in entries]
            metrics[f'lora/{profile}'] = with_intervals([
                (target, result, packs[profile]['criterios']) for (_, packs, target), result in zip(entries, results)
            ])
            dump_new(output / f'lora-{profile}.json', results)
    dump_new(output / 'metricas.json', {**registration, 'particao': args.particao, 'sistemas': metrics})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('congelar', 'preparar', 'comparar'):
        command = commands.add_parser(name)
        command.add_argument('--manifesto', type=Path, required=True)
        command.add_argument('--saida', type=Path, required=True)
        command.add_argument('--perfil', required=name != 'comparar')
        if name != 'preparar':
            command.add_argument('--adaptador', type=Path)
        if name == 'comparar':
            command.add_argument('--particao', choices=('validacao', 'teste'), default='validacao')
            command.add_argument('--registro', type=Path)
    train = commands.add_parser('configurar-treino')
    train.add_argument('--dataset', type=Path, required=True)
    train.add_argument('--receita', type=Path, required=True)
    train.add_argument('--saida', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'congelar':
            data, files = frozen_inputs(args.manifesto)
            if args.perfil not in data['perfis_cmas']:
                raise ValueError('Perfil CMAS desconhecido no manifesto')
            dump_new(args.saida, registration_for(args.manifesto, files, args.perfil, args.adaptador))
        elif args.command == 'preparar':
            prepare(args.manifesto, args.saida, args.perfil)
        elif args.command == 'configurar-treino':
            training_config(args.dataset, args.receita, args.saida)
        else:
            benchmark(args)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f'Experimento de feedback inválido: {exc}\n')


if __name__ == '__main__':
    main()
