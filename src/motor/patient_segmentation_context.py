"""Keep explicit topic changes and recover clearly clinical patient openings."""

import re

from motor.patient_segmentation import (
    PatientBoundaryModel,
    apply_boundary_decisions,
    make_patient_resegmenter,
    plain,
)

POLICY = 'marcadores_e_relato_inicial'
JOIN_THRESHOLD = .52
TOPIC_CHANGE = re.compile(
    r'^(?:e )?(?:alias|a proposito|por falar nisso|outra coisa|mudando de assunto|'
    r'antes que eu esqueca|aproveitando)\b',
)
CLINICAL_REPORT = re.compile(
    r'\b(?:sint[oa]|senti|doeu|dores?|doendo|dormir|dormido|pegar no sono|vomitei|tossi|arroxeou)\b',
)
OBSERVATION = re.compile(r'\b(?:notei|percebi|reparei|apareceu|comecou a|tive|ficou|ficaram)\b')
BODILY_TOPIC = re.compile(
    r'\b(?:pele|unhas?|barriga|mamas?|fezes|urina|suor|sangue|tosse|fome|enjoo|tontura|'
    r'cabeca|bracos?|pernas?|pes?|ouvidos?|olhos?|garganta)\b',
)
ADMINISTRATION = re.compile(r'\b(?:cadastro|recibo|convenio|agendamento|senha|assinatura|carteirinha)\b')


class MarkedBoundaryModel(PatientBoundaryModel):
    def segment(self, text, spans, student, classifier, vocabulary):
        proposed = super().segment(text, spans, student, classifier, vocabulary)
        if proposed == spans:
            return proposed
        predicted_stops = {end for _, end in proposed}
        decisions = [left[1] not in predicted_stops and not TOPIC_CHANGE.match(plain(text[slice(*right)]))
                     for left, right in zip(spans, spans[1:])]
        return apply_boundary_decisions(text, spans, decisions)


def recover_opening_report(primitives, merged, previous, primitive_history):
    if previous or primitive_history or len(primitives) < 2 or len(merged) != 1:
        return merged
    span = merged[0]
    text = plain(span['text'])
    clinical = CLINICAL_REPORT.search(text) or (OBSERVATION.search(text) and BODILY_TOPIC.search(text))
    if (span['tipo'] is None and span['motivos'] == ['baixa_confianca_tipo']
            and clinical and not ADMINISTRATION.search(text)):
        return [dict(span, tipo='relato_espontaneo', status_tipo='ok', motivos=[])]
    return merged


def make_contextual_resegmenter(model, terminology):
    protected = MarkedBoundaryModel(model.weights, model.intercept, JOIN_THRESHOLD, model.provenance)
    segment = make_patient_resegmenter(protected, terminology)

    def resegment(turn, parts, previous, classifier, *, primitive_history=None):
        merged = segment(turn, parts, previous, classifier, primitive_history=primitive_history)
        return recover_opening_report(parts, merged, previous, primitive_history)

    return resegment
