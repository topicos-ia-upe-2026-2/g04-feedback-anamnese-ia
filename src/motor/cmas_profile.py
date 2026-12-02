"""Carrega o perfil candidato e compara seus resultados apenas na validação."""
import argparse
import json
from pathlib import Path

from motor.data import CODE_ROOT, EVIDENCE, sha256
from motor.experiment_pt import adapter_hashes
from motor.model import MODEL_ID, MODEL_REVISION, TEMPLATE_SHA256, pinned_model_path

PROFILE = CODE_ROOT / 'configs/cmas_candidato_v1.json'
CLASSIFICATION_BASELINE = CODE_ROOT / 'configs/cmas_candidato_nomes_v4.json'
VALIDATION = CODE_ROOT / 'examples/classificacao_piloto/valid.jsonl'
BASELINE = EVIDENCE / 'classificacao_piloto/ablacao_presenca_temporal_700.json'


def load_profile(path, system='candidate'):
    from motor.anamnese import CMAS_CONTEXTS, unique_object

    data = json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_object)
    expected = (1, 'candidato_validacao', MODEL_ID, MODEL_REVISION, TEMPLATE_SHA256)
    keys = ('version', 'status', 'model_id', 'model_revision', 'template_sha256')
    if not isinstance(data, dict) or tuple(data.get(key) for key in keys) != expected:
        raise ValueError('Versão, estado ou modelo base do perfil CMAS incompatível')

    canonicalize_values = data.get('canonicalize_values', False)
    if not isinstance(canonicalize_values, bool):
        raise TypeError('canonicalize_values precisa ser booleano')
    resolved = {'canonicalize_values': canonicalize_values}
    for name in ('type_model', 'aliases'):
        asset = data[name]
        path = CODE_ROOT / asset['path']
        if sha256(path) != asset['sha256']:
            raise ValueError(f'Arquivo do perfil divergente do hash registrado: {name}')
        resolved[name] = path
    spec = data['systems'][system]
    weights = CODE_ROOT / spec['weights']
    if weights.suffix != '.safetensors' or adapter_hashes(weights.parent, weights.name) != spec['adapter_hashes']:
        raise ValueError(f'Adaptador do perfil divergente do checkpoint registrado: {system}')
    if spec['context'] not in CMAS_CONTEXTS:
        raise ValueError(f'Contexto CMAS inválido no perfil: {spec["context"]}')
    return {**resolved, 'weights': weights, 'context': spec['context']}


def compare(profile_path):
    from motor.anamnese import (
        ATTRIBUTE_CONTEXT,
        DURATION_CONTEXT,
        GROUNDED_CONTEXT,
        load_aliases,
    )
    from motor.cmas_ablation import BATCH_SIZE, REVISED_CONTEXT
    from motor.pilot_pt import (
        CONFIG,
        check_annotations,
        compare_spans,
        load_classifier,
        predict_validation_checkpoint,
        protocol_hashes,
        read_json,
        read_segment_dialogues,
        run_spec,
        score_dialogues,
    )

    reference = read_json(BASELINE)
    if sha256(VALIDATION) != reference['validation_sha256']:
        raise ValueError('A configuração candidata requer a mesma partição de validação das ablações')
    rows = read_segment_dialogues(VALIDATION, allow_inconclusive=True)
    questions = check_annotations(rows)
    candidate = load_profile(profile_path)
    baseline = load_profile(profile_path, 'lora04')
    classifier = load_classifier(candidate['type_model'], rows)
    aliases = load_aliases(candidate['aliases'])
    model_path = pinned_model_path()
    predictions, batches, systems = {}, {}, {}
    for name, profile in (('lora04', baseline), ('candidate', candidate)):
        mode = profile['context']
        contexts = (mode,)
        if name == 'candidate':
            # Reproduce the prompt order used in the final ablation.
            contexts = ('duas_falas', 'mesma_fala', REVISED_CONTEXT, DURATION_CONTEXT,
                        GROUNDED_CONTEXT, ATTRIBUTE_CONTEXT, mode)
        output, batches[name] = predict_validation_checkpoint(
            profile['weights'], {context: (classifier, context) for context in contexts},
            rows, model_path, BATCH_SIZE, cmas_aliases=aliases,
        )
        predictions[name] = output[mode]
        systems[name] = {
            'spec': run_spec(profile['weights'], profile['type_model'], mode),
            'metrics': score_dialogues(rows, output[mode], aliases),
        }
    if systems['candidate']['metrics'] != reference['conditions']['temporal_presence']:
        raise ValueError('O perfil candidato não reproduziu a ablação de presença temporal')

    def routed_keys(result):
        return {key for key, _, span, _ in compare_spans(rows, result) if span.get('encaminhado_cmas')}

    if routed_keys(predictions['candidate']) != routed_keys(predictions['lora04']):
        raise ValueError('Os sistemas precisam encaminhar os mesmos trechos')
    return {
        'status': 'candidato_validacao', 'profile_sha256': sha256(profile_path),
        'protocol': protocol_hashes(CONFIG, candidate['aliases']),
        'experiment_sha256': sha256(Path(__file__)),
        'validation_sha256': sha256(VALIDATION), 'prior_report_sha256': sha256(BASELINE),
        'validation_dialogues': len(rows), 'validation_questions': questions,
        'batch_size': BATCH_SIZE, 'batch_inference': batches,
        'same_routed_spans': True, 'candidate_ablation_reproduced': True, 'systems': systems,
    }


def main(argv=None):
    from motor.pilot_pt import write_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('use um novo caminho para o relatório')
    try:
        write_report(args.report, compare(args.profile))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Erro: {exc}\n')


if __name__ == '__main__':
    main()
