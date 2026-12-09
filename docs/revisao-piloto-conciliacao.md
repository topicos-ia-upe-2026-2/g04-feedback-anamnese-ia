# Coordenação das revisões do piloto brasileiro

## Distribuição e recebimento

Para a próxima confirmação, use os ZIPs de `data/revisao-classificacao-piloto/confirmacao-r2/`. Entregue o ZIP A a uma pessoa e o ZIP B a outra. Cada arquivo contém a mesma transcrição de 24 diálogos e 348 falas, o guia e duas formas de preencher a ficha. O HTML exporta o JSON final com o hash da transcrição. Compartilhe apenas o ZIP correspondente com cada pessoa. Receba as duas fichas independentes antes de abrir a conciliação. Guarde os retornos originais como `revisao-a.json` e `revisao-b.json`. Preserve os pseudônimos distintos.

## Conciliação

Execute a partir de `src/`. Use uma pasta para as fichas devolvidas e as decisões da conciliação. Os comandos abaixo usam a pasta local onde estão os ZIPs.

```sh
reviews=../data/revisao-classificacao-piloto/confirmacao-r2
packet="$reviews/pacote_cego.json"

.venv/bin/python -m motor.pilot_pt compare-reviews \
  --packet "$packet" --first "$reviews/revisao-a.json" \
  --second "$reviews/revisao-b.json" --output "$reviews/divergencias.json"

.venv/bin/python -m motor.pilot_review preparar \
  --packet "$packet" --first "$reviews/revisao-a.json" \
  --second "$reviews/revisao-b.json" --output "$reviews/conciliacao.json"
```

Use `divergencias.json` como índice das falas a discutir. O arquivo também registra a concordância de falante, o F1 dos limites, a concordância de tipo nos limites coincidentes e o F1 exato de conceito, atributo e ato, antes da conciliação. A ficha de conciliação começa com a anotação A e uma justificativa vazia por divergência. Em cada fala do índice, abra o texto e compare as duas fichas pelos IDs.

1. Resolva o falante e a qualidade. Depois confira os limites e a função de cada trecho.
2. Confira o conceito, os atributos solicitados e o referente em cada pergunta do estudante. Registre em `dialogues` a decisão conciliar, incorporando a anotação A, B ou uma redação acordada.
3. Preencha `resolutions["dialogue_id/turn_id"]` com o conteúdo da divergência e a razão da decisão. Justifique também qualquer outra alteração em relação à revisão A. Mesmo quando a decisão conserva A, registre o motivo se as revisões divergiram.
4. Preserve as duas fichas originais e os hashes na conciliação. Ao concluir, identifique a pessoa responsável em `reviewer_id`, marque `human: true` e mantenha `blind: false`.

Confira a conciliação com o comando abaixo. Ele valida os arquivos, o vínculo com as duas revisões, as justificativas e o mínimo de 24 diálogos e 100 perguntas do estudante. A contagem vem da anotação humana. Se ficar abaixo de 100, registre a quantidade e trate a cobertura do conjunto antes de congelar a referência.

```sh
.venv/bin/python -m motor.pilot_review conferir \
  --packet "$packet" --first "$reviews/revisao-a.json" \
  --second "$reviews/revisao-b.json" --reconciled "$reviews/conciliacao.json"
```

## Conferência das equivalências

Use `cmas_equivalencias_v4.json` e `revisao-equivalencias-v4.json` na pasta da coordenação após a entrega das duas fichas. Confira se cada variante preserva o conceito na categoria indicada e registre as decisões com o hash da versão avaliada. Mantenha as variantes de nome como foram anotadas na referência humana. O dicionário entra na pontuação com equivalências.

Se houver proposta de mudança, registre a categoria, o conceito e a variante, com justificativa. Encaminhe a proposta antes de fechar a versão da pontuação. Marque `reviewed: true` somente quando a revisão da versão indicada pelo hash estiver concluída.

O resultado deste fluxo é a referência humana conciliada. Com as duas fichas, a conciliação e a revisão do dicionário, use o avaliador por perfis para congelar a referência e comparar os três sistemas. [Comandos da avaliação](classificacao-piloto-pt.md#comparação-do-candidato-de-3000-exemplos)
