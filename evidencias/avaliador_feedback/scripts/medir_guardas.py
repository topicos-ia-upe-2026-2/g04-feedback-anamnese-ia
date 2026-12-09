"""Mede as guardas de evidência do avaliador nas falas do conjunto v2 (rótulos por construção)."""
import json
import random
import sys
from collections import Counter, defaultdict

from motor import feedback
from motor import feedback_cases as fc

ROTEIRO = feedback.read_json(fc.ROTEIRO)
RUBRICA = feedback.read_json(fc.RUBRICA)
ITEMS = {i['id']: i for i in RUBRICA['criterios']}

def dialogues():
    pools = fc.pools()
    fams = {'treino': 40, 'validacao': 10, 'teste': 10}
    for part in fc.PARTICOES:
        for fam in range(1, fams[part] + 1):
            person = fc.persona(pools[part], random.Random(f'{fc.SEED}:{part}:{fam}'))
            for var in range(4):
                rng = random.Random(f'{fc.SEED}:{part}:{fam}:{var}')
                choice = fc.plan(person, rng)
                turns = fc.build_turns(person, choice, pools[part], rng)
                yield part, turns, choice

def pack_of(turns, complete=True):
    falas = [{'id': t['id'], 'speaker': t['speaker'], 'text': t['text'],
              'qualidade_incompleta': t.get('qualidade', 'ok') != 'ok'} for t in turns]
    return {'falas': falas, 'itens_roteiro': ROTEIRO['itens'], 'transcricao_completa': complete}

def run(parts):
    m = defaultdict(Counter); errors = defaultdict(list)
    for part, turns, choice in dialogues():
        if part not in parts: continue
        pack = pack_of(turns, choice['corte'] is None)
        for t in turns:
            if t['speaker'] != 'student' or t.get('qualidade'): continue
            keys = {(c, k) for c, _, k in t['events']}
            gold = set()
            if any(c == 'hda_inicio' and k in ('pergunta', 'confirma', 'combinado') for c, k in keys): gold.add('inicio')
            if any(c == 'hda_duracao' and k in ('pergunta', 'confirma', 'combinado') for c, k in keys): gold.add('duracao')
            other = 'outro_tempo' in t['tags']
            # Esclarecimentos, resumos e aprofundamentos podem sustentar o critério sem serem exigidos.
            optional = set()
            if any(c == 'hda_inicio' and k == 'esclarece' for c, k in keys) or 'encerramento' in t['tags']: optional.add('inicio')
            if any(c == 'hda_duracao' and k == 'continuidade' for c, k in keys) or 'encerramento' in t['tags']: optional.add('duracao')
            for axis, crit in (('inicio', 'hda_inicio'), ('duracao', 'hda_duracao')):
                ok = feedback.temporal_cough_evidence(pack, t['id'], axis)
                if axis in gold:
                    m[axis]['aceita' if ok else 'rejeita_valida'] += 1
                    if not ok:
                        i = int(t['id']) - 1
                        ctx = ' | '.join(x['text'] for x in turns[max(0, i - 2):i])
                        errors[f'{axis}:rejeita_valida'].append(f"{t['text']}   <<< {ctx}")
                elif other:
                    m['outro_sintoma'][f'{axis}:aceita_indevida' if ok else f'{axis}:rejeita'] += 1
                    if ok: errors[f'outro:{axis}'].append(t['text'])
                elif (gold and ok):  # eixo trocado
                    m['eixo_trocado'][axis] += 1; errors[f'trocado:{axis}'].append(t['text'])
                elif ok and axis in optional:
                    m['opcional_aceito'][axis] += 1
                elif ok:
                    m['falso_positivo'][axis] += 1; errors[f'fp:{axis}'].append(t['text'])
            allergy = any(c == 'alergias' and k in ('pergunta', 'confirma') for c, k in keys)
            allergy_optional = any(c == 'alergias' for c, k in keys)
            hit = feedback.allergy_evidence(pack, t['id'])
            if allergy:
                m['alergia']['aceita' if hit else 'rejeita_valida'] += 1
                if not hit: errors['alergia:rejeita_valida'].append(t['text'])
            elif hit and allergy_optional:
                m['alergia']['opcional_aceito'] += 1
            elif hit:
                m['alergia']['falso_positivo'] += 1; errors['alergia:fp'].append(t['text'])
    return m, errors

if __name__ == '__main__':
    parts = sys.argv[1].split(',')
    m, errors = run(parts)
    print(json.dumps({k: dict(v) for k, v in m.items()}, ensure_ascii=False))
    if len(sys.argv) > 2:
        for k, v in errors.items():
            print('==', k, len(v))
            for x in sorted(Counter(v).items(), key=lambda kv: -kv[1]): print('   ', x[1], x[0])
