# Diálogos contrastantes para classificação por trecho

Os diálogos são simulações respiratórias escritas em português brasileiro, com personagens fictícios. As anotações foram produzidas junto com os exemplos e formam uma referência diagnóstica provisória. Revisões humanas independentes e conciliação de divergências podem produzir uma versão posterior da referência.

| Partição | Diálogos | Famílias contrastantes | Perguntas | Respostas | Relatos espontâneos | Outras falas |
|---|---:|---:|---:|---:|---:|---:|
| `train.jsonl` | 40 | 20 | 141 | 140 | 61 | 74 |
| `valid.jsonl` | 12 | 6 | 35 | 39 | 17 | 21 |
| `test.jsonl` | 16 | 8 | 48 | 51 | 22 | 40 |

Cada linha JSONL tem `dialogue_id`, `contrast_group` e `turns` em ordem. Cada fala tem `id`, `speaker`, `text` e `trechos`. Cada trecho registra `tipo` e os índices Unicode `inicio` e `fim` no texto original, em intervalo semiaberto. Por exemplo, o primeiro trecho de “Quatro dias. Posso beber água?” vai de `0` a `12`, e seu texto é `text[0:12]`. A pontuação pertence ao trecho que a precede, e espaços entre trechos ficam fora dos intervalos.

## Critérios de anotação

| Tipo | O que anotar |
|---|---|
| `pergunta` | Pedido de informação, autorização ou esclarecimento feito pelo falante durante a conversa. Inclui pedidos indiretos como “Conte o que aconteceu”. |
| `resposta` | Conteúdo que responde a uma pergunta anterior, de qualquer um dos dois falantes. Use o assunto perguntado para decidir onde a resposta termina. |
| `relato_espontaneo` | Conteúdo clínico que o paciente traz por iniciativa própria. Pode surgir logo após uma pergunta sobre um assunto diferente ou depois de uma resposta na mesma fala. |
| `outra_fala` | Saudação, confirmação de escuta, despedida, organização da conversa ou comentário de transição. |

Separe atos que cumpram funções distintas. Mantenha citações, abreviações e números dentro do trecho correspondente. Uma pergunta citada conserva a função do relato ou da resposta em que aparece. Uma pergunta dirigida ao interlocutor tem rótulo próprio, inclusive quando vem depois de uma confirmação ou resposta.

Cada família contém dois diálogos que retomam uma situação ou expressão com funções diferentes. Por exemplo, “Perto do portão da garagem” pode responder onde começou a tosse ou onde foram deixadas as caixas. No segundo caso, a informação sobre a tosse pode aparecer como relato espontâneo na fala seguinte ou em outro trecho da mesma fala. Mantenha a família na mesma partição ao adicionar um diálogo ou uma paráfrase.

O treino inclui uma rodada de exemplos elaborados a partir da análise da validação, com foco em contexto, citações e relatos sem marcação explícita. O SHA-256 de `train.jsonl` é `80d73ae99ae19bf57b74b10cc2fc879a489e6480810654aac402052b7c9342fe`.

O teste foi congelado antes do ajuste. Seu SHA-256 é `f0efc4f60dc51c795917e9cf763180d000f327fded51b860a1701a9eda779c7e`. Use a validação para escolhas de treinamento e limiar. Para a revisão independente, entregue o texto e o guia a duas pessoas sem mostrar os rótulos provisórios. Conserve os dois registros, resolva divergências e congele a nova referência antes da rodada de avaliação seguinte.
