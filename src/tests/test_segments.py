from motor.segments import split_segments, summarize_segment_types, unquoted_text


def fragments(text):
    return [text[start:end] for start, end in split_segments(text)]


def test_split_mixed_acts_preserves_original_unicode_offsets():
    text = '  Quatro dias.  Posso beber água?\nAinda está aqui. '
    assert fragments(text) == ['Quatro dias.', 'Posso beber água?', 'Ainda está aqui.']
    assert split_segments('  \n ') == []


def test_protects_quotes_abbreviations_decimal_and_ellipsis():
    text = 'A Dra. comentou: “Sua febre chegou a 38.5?”; eu... respondi que sim.'
    assert fragments(text) == ['A Dra. comentou: “Sua febre chegou a 38.5?”;', 'eu... respondi que sim.']
    assert '?' not in unquoted_text(text)
    assert len(unquoted_text(text)) == len(text)


def test_splits_explicit_transitions_and_keeps_shared_predicates():
    assert fragments('Foi domingo, e posso pegar água?') == ['Foi domingo,', 'e posso pegar água?']
    assert fragments('Entendi mas diga como isso começou.') == ['Entendi', 'mas diga como isso começou.']
    assert fragments('Você teve tosse e febre à noite?') == ['Você teve tosse e febre à noite?']
    assert fragments('Fale se a tosse começou e passou rápido.') == ['Fale se a tosse começou e passou rápido.']
    assert fragments('Bom dia, pode ficar à vontade.') == ['Bom dia, pode ficar à vontade.']
    assert fragments('Foi ontem, e quando posso voltar?') == ['Foi ontem,', 'e quando posso voltar?']
    assert fragments('Então foi ontem e você fuma?') == ['Então foi ontem', 'e você fuma?']
    assert fragments('Você sabe desde quando e onde dói?') == ['Você sabe desde quando e onde dói?']


def test_apostrophe_inside_smart_quotes_preserves_the_quotation():
    text = 'Ela falou: ‘Beba um copo d’água. Depois, descanse.’; segue assim.'
    assert fragments(text) == ['Ela falou: ‘Beba um copo d’água. Depois, descanse.’;', 'segue assim.']


def test_terminal_question_after_quote_is_kept_and_only_its_mark_is_visible():
    text = 'Ele disse "Faz frio aqui?" ontem. E agora, onde dói?'
    assert fragments(text) == ['Ele disse "Faz frio aqui?" ontem.', 'E agora, onde dói?']
    assert unquoted_text(text).count('?') == 1


def test_period_inside_a_terminal_quote_can_end_the_outer_sentence():
    text = 'Você disse: “Tive febre ontem.” Ainda está com febre?'
    assert fragments(text) == ['Você disse: “Tive febre ontem.”', 'Ainda está com febre?']


def test_common_abbreviation_and_consecutive_delimiters_stay_intact():
    assert fragments('Estou bem, p. ex. hoje; então posso sair?') == [
        'Estou bem, p. ex. hoje;', 'então posso sair?',
    ]
    assert fragments('Certo.; Você usa remédio?') == ['Certo.;', 'Você usa remédio?']


def test_summarize_keeps_legacy_priority():
    assert summarize_segment_types(['resposta', 'pergunta']) == 'pergunta'
    assert summarize_segment_types([None, 'relato_espontaneo', 'outra_fala']) == 'relato_espontaneo'
    assert summarize_segment_types([None, None]) is None
