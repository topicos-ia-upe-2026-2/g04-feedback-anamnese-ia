"""Gera fichas de feedback, importa revisões e reúne o consenso do teste cego."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from motor import feedback, feedback_experiment
from motor.anamnese import validate_dialogue
from motor.data import sha256

FORM = Path(__file__).resolve().parents[1] / 'configs/feedback_ficha_preceptor.html'


def public_packet(cases, partition, rubric, roteiro):
    return {
        'particao': partition, 'rubrica': rubric, 'roteiro': roteiro,
        'dialogos': [
            {'dialogue_id': case['dialogue_id'], 'turns': case['turns'],
             'transcricao_completa': case.get('transcricao_completa', True)}
            for case in cases if case['particao'] == partition
        ],
    }


def export_packets(root, output):
    cases = feedback.read_json(root / 'casos.json')
    rubric = feedback.read_json(root / 'rubrica.json')
    roteiro = feedback.read_json(root / 'roteiro.json')
    feedback_experiment.verify_groups(cases)
    feedback.validate_rubrica(rubric, roteiro)
    for case in cases:
        validate_dialogue(case)
    template = FORM.read_text(encoding='utf-8')
    output.mkdir(parents=True, exist_ok=False)
    for partition in feedback_experiment.PARTITIONS:
        packet = public_packet(cases, partition, rubric, roteiro)
        if not packet['dialogos']:
            raise ValueError(f'Partição sem diálogos: {partition}')
        source = output / f'pacote-{partition}.json'
        feedback_experiment.dump_new(source, packet)
        slots = ('A', 'B') if partition == 'teste' else ('desenvolvimento',)
        for slot in slots:
            data = json.dumps(
                {'pacote': packet, 'pacote_sha256': sha256(source), 'ficha': slot},
                ensure_ascii=False,
            ).replace('<', '\\u003c')
            html = template.replace('__PACKET_JSON__', data)
            name = f'{partition}-{slot}'
            with ZipFile(output / f'{name}.zip', 'x', compression=ZIP_DEFLATED) as archive:
                archive.writestr('ficha.html', html)
                archive.write(source, 'pacote.json')


def validate_labels(packet, labels):
    cases = {row['dialogue_id']: row for row in packet['dialogos']}
    if not isinstance(labels, dict) or labels.keys() != cases.keys():
        raise ValueError('Cada diálogo do pacote precisa de uma avaliação')
    for identifier, case in cases.items():
        turns = [{**turn, 'qualidade_incompleta':
                  turn.get('qualidade', 'ok') != 'ok' or
                  turn['speaker'] not in ('student', 'patient') or not feedback.is_text(turn['text'])}
                 for turn in case['turns']]
        pack = {'criterios': packet['rubrica']['criterios'], 'falas': turns,
                'transcricao_completa': case['transcricao_completa']}
        try:
            normalized = feedback.validate_findings(
                labels[identifier], pack, reference=packet['particao'] != 'treino',
            )
            if any(labels[identifier][key]['estado'] != value['estado'] for key, value in normalized.items()):
                raise ValueError('Critério marcado ausente com evidência incompleta. Use inconclusivo.')
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'Ficha do diálogo {identifier}: {exc}') from exc


def read_review(path, source, packet, slot):
    record = feedback.read_json(path)
    if (not feedback.is_text(record.get('revisor')) or record.get('revisao_humana_independente') is not True
            or record.get('ficha') != slot or record.get('pacote_sha256') != sha256(source)):
        raise ValueError(f'Ficha {slot} sem pseudônimo, declaração ou vínculo com o pacote original')
    validate_labels(packet, record['avaliacoes'])
    return {**record, 'revisor': record['revisor'].strip()}


def judgment(row):
    return row['estado'], row.get('nivel'), frozenset(row.get('falas', ()))


def disagreements(a, b, final=None):
    return {f'{dialogue}/{criterion}' for dialogue, criteria in a.items() for criterion, row in criteria.items()
            if judgment(row) != judgment(b[dialogue][criterion])
            or (final is not None and row != final[dialogue][criterion])}


def reconciled(first, second, final):
    if first['revisor'].strip().casefold() == second['revisor'].strip().casefold():
        raise ValueError('O teste exige dois preceptores distintos')
    a, b, agreed = first['avaliacoes'], second['avaliacoes'], final['avaliacoes']
    needed = disagreements(a, b, agreed)
    notes = final['resolucoes']
    if notes.keys() != needed or not all(feedback.is_text(note) for note in notes.values()):
        raise ValueError('Registre um motivo para cada divergência ou alteração da ficha A')
    result = {}
    for dialogue, rows in agreed.items():
        decisions = {key.partition('/')[2]: value for key, value in notes.items() if key.startswith(dialogue + '/')}
        result[dialogue] = {'revisores': [first['revisor'], second['revisor']], 'avaliacao': rows,
                            'conciliacao': 'Decisões registradas.' if decisions else 'Fichas coincidentes.',
                            'resolucoes': decisions}
    return result


def save_labels(output, labels, *, provenance):
    if not all(identifier.isalnum() for identifier in labels):
        raise ValueError('Identificador de diálogo inválido')
    output.mkdir(parents=True, exist_ok=True)
    if any((output / (identifier + '.json')).exists() for identifier in labels):
        raise FileExistsError('Já há referências nessa partição. Preserve-as antes de importar outra rodada.')
    for identifier, label in labels.items():
        feedback_experiment.dump_new(output / (identifier + '.json'), {**label, 'proveniencia': provenance})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('exportar')
    export.add_argument('--casos', type=Path, required=True)
    export.add_argument('--saida', type=Path, required=True)
    for name in ('receber', 'preparar-conciliacao', 'conciliar'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--pacote', type=Path, required=True)
        cmd.add_argument('--saida', type=Path, required=True)
        if name == 'receber':
            cmd.add_argument('--ficha', type=Path, required=True)
        else:
            cmd.add_argument('--primeira', type=Path, required=True)
            cmd.add_argument('--segunda', type=Path, required=True)
        if name == 'conciliar':
            cmd.add_argument('--consenso', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'exportar':
            export_packets(args.casos, args.saida)
            return
        packet = feedback.read_json(args.pacote)
        source_hash = sha256(args.pacote)
        if args.command == 'receber':
            if packet['particao'] not in ('treino', 'validacao'):
                raise ValueError('Use as duas fichas e conciliação para o teste cego')
            record = read_review(args.ficha, args.pacote, packet, 'desenvolvimento')
            labels = {identifier: {'revisores': [record['revisor']], 'avaliacao': evaluation}
                      for identifier, evaluation in record['avaliacoes'].items()}
            save_labels(args.saida, labels, provenance={
                'pacote_sha256': source_hash, 'ficha_sha256': sha256(args.ficha),
            })
            return
        if packet['particao'] != 'teste':
            raise ValueError('Use a conciliação com o pacote do teste')
        first = read_review(args.primeira, args.pacote, packet, 'A')
        second = read_review(args.segunda, args.pacote, packet, 'B')
        if first['revisor'].casefold() == second['revisor'].casefold():
            raise ValueError('O teste exige dois preceptores distintos')
        identity = {'pacote_sha256': source_hash, 'ficha_a_sha256': sha256(args.primeira),
                    'ficha_b_sha256': sha256(args.segunda)}
        if args.command == 'preparar-conciliacao':
            a, b = first['avaliacoes'], second['avaliacoes']
            diff = {}
            for key in sorted(disagreements(a, b)):
                dialogue, criterion = key.split('/')
                diff[key] = {'A': a[dialogue][criterion], 'B': b[dialogue][criterion]}
            feedback_experiment.dump_new(args.saida, {
                **identity, 'confirmada': False, 'avaliacoes': a,
                'divergencias': diff, 'resolucoes': dict.fromkeys(diff, ''),
            })
        else:
            final = feedback.read_json(args.consenso)
            if final.get('confirmada') is not True or any(final.get(key) != value for key, value in identity.items()):
                raise ValueError('Confirme a conciliação vinculada às fichas originais')
            validate_labels(packet, final['avaliacoes'])
            labels = reconciled(first, second, final)
            save_labels(args.saida, labels, provenance={**identity, 'consenso_sha256': sha256(args.consenso)})
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.exit(2, f'Erro na revisão de feedback: {exc}\n')


if __name__ == '__main__':
    main()
