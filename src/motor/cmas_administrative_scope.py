"""Recognize narrowly specified room logistics inside correctly routed questions."""

import re

from motor.cmas_concept_grounding import normalized_words, visible_words

LIGHT_FOR_PAPERWORK = re.compile(
    r'(?:posso|podemos) (?:ligar|acender|apagar|ajustar) (?:a (?:luz|luminária|lâmpada)|o abajur)'
    r'(?: (?:pequena|pequeno|da mesa|da sala))? (?:para|pra) (?:(?:a )?gente )?'
    r'(?:ler|ver|enxergar) (?:a|as|o|os) (?:anotações|anotação|formulário|ficha|papéis|papel)'
    r'(?: (?:melhor|sem reflexo|da mesa))?\?',
)
OBJECT_LOCATION = re.compile(
    r'(?:pode|poderia) (?:me )?(?:dizer|indicar|mostrar) onde (?:deixa|fica|está|coloca|põe)'
    r' (?:o|a) (?:cinzeiro|prancheta|caneta|pasta|ficha|copo|cadeira)'
    r'(?: que (?:está|ficou))? (?:aqui|(?:na|nesta|nessa) (?:mesa|bancada|sala))\?',
)


def filter_room_organization(text, acts):
    if not acts:
        return acts
    question = visible_words(text)
    if question != normalized_words(text):
        return acts
    if LIGHT_FOR_PAPERWORK.fullmatch(question) or OBJECT_LOCATION.fullmatch(question):
        return []
    return acts
