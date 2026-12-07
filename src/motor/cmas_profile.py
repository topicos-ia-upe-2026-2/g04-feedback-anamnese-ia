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
INFERENCE_FLAGS = (
    'patient_context', 'student_scope', 'scoped_cmas', 'room_organization_guard',
    'boundary_r10', 'boundary_r10_joins', 'boundary_r10_patient',
)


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
    if 'terminology' in spec:
        asset = spec['terminology']
        terminology = CODE_ROOT / asset['path']
        if sha256(terminology) != asset['sha256']:
            raise ValueError('Arquivo de terminologia do perfil divergente do hash registrado')
        resolved['terminology'] = terminology
    for name, label in (('patient_boundary_model', 'segmentação do paciente'),
                        ('training_groups', 'grupos de treino do extrator')):
        if name in spec:
            asset = spec[name]
            path = CODE_ROOT / asset['path']
            if sha256(path) != asset['sha256']:
                raise ValueError(f'Arquivo de {label} divergente do hash registrado')
            resolved[name] = path
    for name in INFERENCE_FLAGS:
        if name in spec:
            if not isinstance(spec[name], bool):
                raise TypeError(f'{name} precisa ser booleano')
            resolved[name] = spec[name]
    if 'patient_boundary_policy' in spec:
        from motor.patient_segmentation_context import POLICY

        if spec['patient_boundary_policy'] != POLICY or 'patient_boundary_model' not in resolved:
            raise ValueError('Política de segmentação do paciente inválida ou sem modelo associado')
        resolved['patient_boundary_policy'] = POLICY
    return {**resolved, 'weights': weights, 'context': spec['context']}


def inference_options(profile, aliases):
    from motor.anamnese import load_aliases

    options = {}
    if profile.get('terminology'):
        terminology = load_aliases(profile['terminology'])
        if any(terminology.get(key, value) != value for key, value in aliases.items()):
            raise ValueError('A terminologia de inferência diverge do dicionário de avaliação')
        options['cmas_terminology'] = {**terminology, **aliases}
    for flag in INFERENCE_FLAGS:
        if profile.get(flag):
            options[flag] = True
    if profile.get('patient_boundary_model'):
        from motor.patient_segmentation import make_patient_resegmenter
        from motor.patient_segmentation_context import make_contextual_resegmenter

        factory = make_contextual_resegmenter if profile.get('patient_boundary_policy') else make_patient_resegmenter
        options['patient_segmenter'] = factory(
            patient_boundary_model(profile), options.get('cmas_terminology', aliases),
        )
    return options


def patient_boundary_model(profile):
    from motor.patient_segmentation import PatientBoundaryModel

    model = PatientBoundaryModel.load(profile['patient_boundary_model'])
    if model.provenance.get('shared_type_sha256') != sha256(profile['type_model']):
        raise ValueError('O modelo de segmentação precisa do classificador usado no treino')
    terminology = sha256(profile['terminology']) if profile.get('terminology') else None
    if model.provenance.get('terminology_sha256') != terminology:
        raise ValueError('O modelo de segmentação precisa da terminologia usada no treino')
    return model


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
