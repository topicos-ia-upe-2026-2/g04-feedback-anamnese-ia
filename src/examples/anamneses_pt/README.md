# Anamneses respiratórias simuladas em português

Os diálogos foram escritos em português para o piloto, com personagens fictícios. Cada linha JSONL contém um diálogo e seus turnos em ordem. A referência é preliminar e provém da autoria dos exemplos. A revisão por duas pessoas e a conciliação de divergências estão pendentes. O teste separado serve como avaliação diagnóstica do piloto.

| Tipo | Critério de anotação |
|---|---|
| `pergunta` | Pedido de informação, inclusive pedido indireto sem interrogação e pergunta do paciente. Tem prioridade quando aparece junto de uma resposta ou relato. |
| `resposta` | Retoma o assunto de uma pergunta anterior. Pode incluir informação adicional e pode ser dada pelo estudante. |
| `relato_espontaneo` | Informação clínica trazida pelo paciente por iniciativa própria, inclusive após uma troca sobre outro assunto. |
| `outra_fala` | Saudação, agradecimento, transição, confirmação de escuta e enunciado organizacional. |

Nas perguntas do estudante, `acts` registra o que o turno investigou no CMAS. Cada ato contém `slot`, `value` (conceito em inglês, vazio quando inespecífico) e `attributes`. Os demais turnos têm lista vazia na referência CMAS, independentemente do tipo.

Treino, validação e teste contêm respectivamente 12, 6 e 8 diálogos. Preserve a partição por diálogo ao revisar ou ampliar os exemplos. A revisão humana deve registrar as duas primeiras anotações separadas, resolver divergências em conjunto e congelar a versão antes de reavaliar um classificador escolhido.
