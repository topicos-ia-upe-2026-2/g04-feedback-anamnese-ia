"""Prepara e confere a conciliação humana sem executar a avaliação."""
import argparse
from pathlib import Path

from motor.data import sha256
from motor.pilot_pt import (
    MIN_DIALOGUES,
    MIN_QUESTIONS,
    check_annotations,
    compare_reviews,
    read_review,
    verify_reconciliation,
    write_report,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('preparar')
    check = commands.add_parser('conferir')
    for command in (prepare, check):
        for name in ('packet', 'first', 'second'):
            command.add_argument('--' + name, type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    check.add_argument('--reconciled', type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        first = read_review(args.first, args.packet)
        second = read_review(args.second, args.packet)
        if first['reviewer_id'].strip().casefold() == second['reviewer_id'].strip().casefold():
            raise ValueError('Forneça a revisão de duas pessoas distintas')
        review_hashes = {'first': sha256(args.first), 'second': sha256(args.second)}
        if args.command == 'preparar':
            resolutions = dict.fromkeys(compare_reviews(first['dialogues'], second['dialogues']), '')
            write_report(args.output, {
                'reviewer_id': '', 'human': False, 'blind': False,
                'source_sha256': first['source_sha256'], 'review_sha256': review_hashes,
                'dialogues': first['dialogues'], 'resolutions': resolutions,
            })
            print(f'Ficha de conciliação criada com {len(resolutions)} divergências.')
        else:
            reconciled = read_review(args.reconciled, args.packet, reconciled=True)
            if reconciled.get('blind') is not False or reconciled.get('review_sha256') != review_hashes:
                raise ValueError('A conciliação deve manter a indicação de revisão aberta e os hashes de A e B')
            verify_reconciliation(first, second, reconciled)
            dialogues = len(reconciled['dialogues'])
            questions = check_annotations(reconciled['dialogues'])
            if dialogues < MIN_DIALOGUES or questions < MIN_QUESTIONS:
                raise ValueError(f'A referência precisa de pelo menos {MIN_DIALOGUES} diálogos '
                                 f'e {MIN_QUESTIONS} perguntas do estudante')
            print(f'Conciliação conferida: {dialogues} diálogos, {questions} perguntas, '
                  f'{len(reconciled["resolutions"])} decisões registradas.')
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
