"""Prepare and audit the R9 CMAS extractor training and selection samples."""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

from motor.anamnese import load_aliases
from motor.cmas_contextual_training import (
    LOSS_FILE,
    SEED,
    TRAIN_FILE,
    balanced_rehearsal,
    counts,
    training_rows,
)
from motor.data import sha256
from motor.evaluate import act_set
from motor.experiment_pt import check_group_boundaries, validate_rows
from motor.pilot_pt import (
    check_annotations,
    compare_spans,
    equivalent_acts,
    read_json,
    read_segment_dialogues,
)
from motor.prepare_pt import save_json, save_jsonl
from motor.segment_type import validate_disjoint

DATA = Path('data/cmas-otimizacao-r9')
EXAMPLES = Path('examples/classificacao_piloto')
ALIASES = Path('configs/cmas_equivalencias_v4.json')
CONTRASTS = Path('configs/cmas_contrastes_r9.json')
RECIPE = Path('configs/lora_vinculo_r9.yaml')
REHEARSAL = Path('data/cmas-otimizacao-r4/balanced_pt/train_rows.jsonl')
LOSS = Path('data/cmas-otimizacao-r4/valid_loss_rows.jsonl')
HISTORICAL = Path('../evidencias/classificacao_piloto/otimizacao_vinculo_r6_r7.json')
SELECTION = 'selection.jsonl'

ELLIPSES = (
    'E desde quando isso vem acontecendo?', 'Há quanto tempo você percebe isso?',
    'E qual foi o primeiro dia em que notou isso?', 'Desde que dia ficou assim?',
    'Você lembra desde que mês isso começou?', 'Isso começou faz quantas semanas?',
    'Desde quando você notou essa mudança?', 'Faz quantos dias que percebe isso?',
    'Você se lembra desde quando está desse jeito?', 'Há quantos meses isso vem se repetindo?',
    'E desde que semana tem sido assim?', 'Faz quanto tempo que passou a sentir isso?',
    'Em que época isso começou a aparecer?', 'Desde que período notou isso?',
    'Você consegue dizer há quanto tempo começou?', 'E desde quando começou a reparar nisso?',
    'Você lembra desde qual mês tem sentido isso?', 'Quantos dias já faz desde que isso apareceu?',
    'Isso começou há quantas semanas mais ou menos?', 'Pode estimar desde quando começou?',
    'Faz mais ou menos quanto tempo que está assim?', 'Desde que época vem acontecendo isso?',
    'Faz quantos meses que começou a notar isso?', 'Desde quando você tem percebido isso?',
    'Qual foi a época em que começou a sentir isso?', 'Faz quantos dias que isso apareceu pela primeira vez?',
    'Isso vem ocorrendo desde que semana?', 'Desde quando tem notado essa alteração?',
    'Já faz quantos meses desde que isso começou?', 'Faz mais ou menos quantos dias que começou?',
)


def question_key(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def unique_questions(rows, excluded=()):
    seen = {question_key(text) for text in excluded}
    for row in rows:
        key = question_key(row['text'])
        if key not in seen:
            seen.add(key)
            yield row


def reserve_selection(dialogues, group_count):
    groups = sorted({row['contrast_group'] for row in dialogues})
    held_out = set(random.Random(SEED).sample(groups, group_count))
    return ([row for row in dialogues if row['contrast_group'] not in held_out],
            [row for row in dialogues if row['contrast_group'] in held_out])


def contrast_rows(path, aliases):
    for index, example in enumerate(read_json(path)):
        a, a_slot, a_name, b, b_slot, b_name, admin = example
        family = f'contraste-r9-{index + 1:02}'
        onset, frequency = 'since when check', 'frequency check'

        def act(slot, name, *attrs):
            return {'slot': slot, 'value': name, 'attributes': list(attrs)}

        full_history = [{'speaker': 'patient', 'text': f'Vim falar sobre {a} e sobre {b}.'}]
        recent = [{'speaker': 'student', 'text': 'Vamos falar do primeiro ponto.'},
                  {'speaker': 'patient', 'text': f'O que mais me incomoda é {a}.'}]
        dual = (
            f'Me diga desde quando percebe {a} e com que frequência nota {b}.',
            f'Quando foi que começou a notar {a} e quantas vezes na semana percebe {b}?',
            f'Em relação a {a}, há quanto tempo começou, e {b}, quantas vezes costuma acontecer?',
        )[index % 3]
        single = (
            f'Desde quando percebe {a} e em quantos dias da semana isso acontece?',
            f'Faz quanto tempo que você nota {a} e quantas vezes por mês isso se repete?',
            f'Quero saber desde que semana você percebe {a} e com que frequência tem isso.',
        )[index % 3]
        indirect = (
            f'Já anotei sobre {a}. Me conte com que frequência você percebe {b}.',
            f'Quanto a {a}, já ficou claro. Diga quantas vezes por semana você nota {b}.',
            f'Você também falou de {a}. Quero que me conte em quantos dias do mês percebe {b}.',
        )[index % 3]
        examples = (
            (dual, [act(a_slot, a_name, onset), act(b_slot, b_name, frequency)], full_history),
            (single, [act(a_slot, a_name, onset, frequency)], full_history),
            (indirect.split('. ', 1)[1], [act(b_slot, b_name, frequency)],
             [*full_history, {'speaker': 'student', 'text': indirect.split('. ', 1)[0] + '.'}]),
            (ELLIPSES[index], [act(a_slot, a_name, onset)], recent),
            (admin, [], full_history),
        )
        for uid, (text, acts, history) in enumerate(examples, 1):
            yield {'dialogue_id': f'{family}-{uid}', 'group_id': family, 'uid': str(uid),
                   'language': 'pt', 'text': text, 'history': history, 'acts': equivalent_acts(acts, aliases)}


def attribute_signature(acts):
    return Counter((act['slot'], tuple(sorted(act['attributes']))) for act in acts)


def audit_errors(dialogues, predictions, aliases):
    evidence = {(d['dialogue_id'], t['id']): (t['text'], d['turns'][i - 2 if i >= 2 else 0:i])
                for d in dialogues for i, t in enumerate(d['turns'])}
    for key, reference, prediction, _ in compare_spans(dialogues, predictions):
        gold = equivalent_acts(reference.get('acts', []), aliases)
        actual = equivalent_acts(prediction.get('atos_cmas') or [], aliases)
        invalid = prediction.get('encaminhado_cmas', False) and prediction.get('atos_cmas') is None
        if not invalid and act_set(gold) == act_set(actual):
            continue
        gold_concepts = {(a['slot'], a['value']) for a in gold}
        actual_concepts = {(a['slot'], a['value']) for a in actual}
        missing, extra = gold_concepts - actual_concepts, actual_concepts - gold_concepts
        reasons = []
        if missing and not extra:
            reasons.append('ato_ausente')
        if extra and not missing:
            reasons.append('ato_clinico_indevido')
        for slot, value in missing:
            if any(v == value and s != slot for s, v in extra):
                reasons.append('categoria_errada')
            elif any(s == slot and set(question_key(v).split()) < set(question_key(value).split())
                     for s, v in extra):
                reasons.append('conceito_amplo')
            elif extra:
                reasons.append('referente_errado')
        if any(item[:2] in gold_concepts & actual_concepts
               for item in act_set(gold, 'attribute') ^ act_set(actual, 'attribute')):
            reasons.append('atributo_ligado_incorretamente')
        if invalid and not reasons:
            reasons.append('ato_ausente')
        dialogue_id, turn_id, start, end = key
        text, history = evidence[dialogue_id, turn_id]
        doubtful = attribute_signature(gold) == attribute_signature(actual) and bool(missing and extra)
        yield {
            'dialogue_id': dialogue_id, 'turn_id': turn_id, 'inicio': start, 'fim': end, 'trecho': text[start:end],
            'contexto': [{'speaker': t['speaker'], 'text': t['text']} for t in history],
            'gold': gold, 'prediction': actual, 'classificacao_preliminar': sorted(set(reasons)),
            'json_invalido': invalid, 'equivalencia_v4_para_revisao': doubtful,
        }


def load_rounds(aliases):
    evidence = read_json(HISTORICAL)
    sources, dialogues, diagnostics = {}, {}, []
    for n in (6, 7, 8):
        path = EXAMPLES / f'valid_contexto_r{n}.jsonl'
        prediction = Path(f'artifacts/cmas-otimizacao-r{n}/predicoes_r{n}_candidato.json')
        expected = evidence[f'r{n}']
        result = Path(expected['full_result']['path_from_src'])
        if sha256(path) != expected['validation_sha256'] or sha256(result) != expected['full_result']['sha256']:
            raise ValueError(f'A referência ou o relatório do R{n} mudou')
        metadata = read_json(result)['systems']['candidato']
        if metadata.get('prediction_sha256') is not None and metadata['prediction_sha256'] != sha256(prediction):
            raise ValueError(f'As predições do R{n} mudaram')
        dialogues[n] = read_segment_dialogues(path, allow_inconclusive=True)
        check_annotations(dialogues[n])
        diagnostics.extend(dict(record, rodada=n) for record in
                           audit_errors(dialogues[n], read_json(prediction)['predictions'], aliases))
        sources[f'r{n}'] = {'reference_sha256': sha256(path), 'predictions_sha256': sha256(prediction),
                            'result_sha256': sha256(result)}
    return sources, dialogues, diagnostics


def prepare(output):
    aliases = load_aliases(ALIASES)
    sources, rounds, diagnostics = load_rounds(aliases)
    r8_train, selection = reserve_selection(rounds[8], 10)
    opened = rounds[6] + rounds[7] + r8_train
    validate_disjoint(opened, selection)
    loss = validate_rows(LOSS)
    contrast = list(contrast_rows(CONTRASTS, aliases))
    reserved = [r['text'] for r in training_rows(selection, aliases, student_scope=True)]
    loss_text = [r['text'] for r in loss]
    excluded = [*reserved, *loss_text]
    if len(list(unique_questions(contrast, excluded))) != 150:
        raise ValueError('O contraste contém duplicata ou pergunta reservada')
    failures = {(r['dialogue_id'], f"{r['turn_id']}:{r['inicio']}:{r['fim']}") for r in diagnostics}
    rng = random.Random(SEED)
    native = list(training_rows(opened, aliases, student_scope=True))
    rng.shuffle(native)
    native.sort(key=lambda row: ((row['dialogue_id'], row['uid']) not in failures))
    excluded.extend(r['text'] for r in contrast)
    reviewed = list(unique_questions(native, excluded))[:300]
    excluded.extend(r['text'] for r in reviewed)
    old = balanced_rehearsal(list(unique_questions(validate_rows(REHEARSAL), excluded)), 150, rng)
    held = list(training_rows(selection, aliases, student_scope=True))
    check_group_boundaries(selection=held, reviewed=reviewed, contrast=contrast, rehearsal=old, loss=loss)
    if len(reviewed) != 300:
        raise ValueError('O desenvolvimento aberto tem menos de 300 perguntas elegíveis')
    train = reviewed + contrast + old
    rng.shuffle(train)
    (output / 'balanced_pt').mkdir(parents=True, exist_ok=False)
    for name, rows in ((TRAIN_FILE, train), (LOSS_FILE, loss), (SELECTION, selection), ('auditoria.jsonl', diagnostics)):
        save_jsonl(output / name, rows)
    validate_rows(output / TRAIN_FILE)
    manifest = {
        'status': 'desenvolvimento', 'seed': SEED, 'sources': sources,
        'aliases_sha256': sha256(ALIASES), 'contrasts_sha256': sha256(CONTRASTS),
        'rehearsal_sha256': sha256(REHEARSAL), 'recipe_sha256': sha256(RECIPE),
        'training': counts(train), 'reviewed': counts(reviewed), 'contrast': counts(contrast),
        'rehearsal': counts(old), 'loss': counts(loss),
        'selection': {'groups': sorted(row['contrast_group'] for row in selection), 'questions': len(held)},
        'audit': {'spans': len(diagnostics), 'classes': dict(Counter(
            label for row in diagnostics for label in row['classificacao_preliminar'])),
            'equivalences_to_review': sum(row['equivalencia_v4_para_revisao'] for row in diagnostics)},
        'files': {name: {'sha256': sha256(output / name)}
                  for name in (TRAIN_FILE, LOSS_FILE, SELECTION, 'auditoria.jsonl')},
    }
    save_json(output / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA)
    manifest = prepare(parser.parse_args().output)
    print(f"Treino: {manifest['training']['rows']} exemplos. Seleção: {manifest['selection']['questions']} perguntas.")


if __name__ == '__main__':
    main()
