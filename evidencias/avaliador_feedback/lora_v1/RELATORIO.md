# Primeiro LoRA assistido de feedback respiratório

O piloto usou as classificações reais do CARE-MediTOD R5 e alvos assistidos para casos fictícios.
Os 105 diálogos cobrem 35 famílias, agrupadas nas partições de 60 para treino, 15 para validação e 30 para teste.
A anotação dos 30 casos reservados foi salva após a seleção do checkpoint. As duas fichas humanas do teste permanecem independentes.

## Treino e escolha do checkpoint

- Qwen3-4B-Instruct-2507 com LoRA de rank 8 nas projeções Q e V de oito camadas.
- 60 passos, uma passagem pelos 60 diálogos, e 32120 tokens supervisionados registrados pelo MLX.
- Adam, taxa de aprendizagem 0,00003, lote 1, máscara do prompt e limite de contexto de treino de 8.192 tokens.
- Checkpoint selecionado no passo 60 pela menor perda por token do alvo nos 15 diálogos de validação.

| Modelo ou checkpoint | Perda de validação |
|---|---:|
| Qwen base antes do treino | 0,997 |
| Passo 30 | 0,194 |
| Passo 60 | 0,070 |

## Comparação exploratória nos 30 casos reservados

As métricas abaixo medem concordância com a referência assistida desta rodada.
Uma geração rejeitada conta como erro na correspondência de estados. O critério crítico avalia a checagem de alergias no roteiro respiratório.

| Sistema | Saídas completas | Estados coincidentes | Omissões críticas detectadas | Falsos alertas críticos | Omissões não confirmadas |
|---|---:|---:|---:|---:|---:|
| Regras do roteiro | Cobertura por regras | 135/330 | 0/11 | 0 | 9 |
| Qwen base | 17/30 | 197/330 | 1/11 | 0 | 3 |
| Qwen com LoRA | 30/30 | 297/330 | 11/11 | 0 | 12 |

Os 30 diálogos representam dez famílias sintéticas do mesmo roteiro. Houve 22 de 183 falas do estudante com texto idêntico ao de uma fala no treino. A comparação fixa as entradas R5 nos dois modelos geradores. A auditoria humana deve verificar se os trechos citados sustentam cada justificativa, com atenção às omissões críticas e às entrevistas incompletas. Use as fichas A e B originais para os pareceres independentes e preserve a origem assistida deste relatório.

- [Seleção e hashes do adaptador](selecao.json)
- [Métricas detalhadas do teste assistido](comparacao_teste_assistido.json)
