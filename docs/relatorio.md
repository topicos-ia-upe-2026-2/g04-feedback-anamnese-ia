# Relatório técnico — Motor de IA para feedback educacional de anamnese

**Grupo:** G04 | **Integrantes:** Leonardo Marcelo, André Lucas | **2026.2** | **Entrega:** E4

Este relatório reúne o problema, o método, os dados, os experimentos, os resultados e as limitações do projeto. Todo
número citado vem de um arquivo de evidência versionado, indicado ao lado. A apresentação está em
[`apresentacao/index.html`](apresentacao/index.html), e a explicação do treino do avaliador para o público, em
[`explicacao-treino-avaliador.md`](explicacao-treino-avaliador.md).

## 1. Problema e contexto

A cliente é uma docente de semiologia que acompanha mais de vinte estudantes no ambulatório e não consegue dar retorno
individual sobre cada anamnese. Hoje o retorno depende da observação direta, que é rara, e da autoavaliação do
estudante, que é pouco precisa. O sistema recebe a entrevista do estudante com o paciente e devolve um feedback
formativo: o que foi bem investigado, o que ficou parcial e o que faltou investigar. **Não diagnostica, não prescreve e
não recomenda conduta.** Detalhes, evidência inicial e escopo em [`E1-definicao.md`](E1-definicao.md), seções 1 e 2, e
na [entrevista com a cliente](../evidencias/entrevista_cliente.md).

## 2. Método

O pipeline tem três estágios, cada um com o seu modelo ou regra:

1. **Classificação por trecho.** A transcrição revisada é segmentada e cada trecho recebe um tipo: pergunta do
   estudante, resposta, relato espontâneo ou outra fala.
2. **Extração CMAS.** Cada pergunta do estudante, com o contexto, vai para o Qwen3-4B ajustado com LoRA, que emite os
   atos `inquire` do esquema CMAS do MediTOD (categoria, conceito e atributos investigados). Um dicionário padroniza
   os nomes, e o resultado é cruzado com o roteiro do caso. A saída é o JSON de classificação, com as falas e os
   intervalos de caracteres que sustentam cada item.
3. **Avaliação formativa.** O avaliador recebe a classificação, a transcrição e uma rubrica de 11 critérios em cinco
   dimensões. Ele julga cada critério (exemplar, adequado, parcial, ausente, inconclusivo ou não aplicável), cita as
   falas de evidência e escreve ações de melhoria. Uma segunda leitura e guardas de evidência sem modelo conferem os
   critérios temporais e as omissões antes de qualquer omissão virar sugestão de melhoria.

A correspondência com o artigo-base (MediTOD, Saley et al., 2024) está no estágio 2: usamos o esquema CMAS e o ajuste
supervisionado de um modelo de linguagem para extrair atos de diálogo. Aplicar o CMAS às perguntas do entrevistador é
uma **tarefa adaptada**: o artigo avalia a NLU das falas do paciente, e o F1 de 0,7139 do artigo não é comparável aos
nossos números. A rubrica e o avaliador são contribuição do grupo. [Decisões D1 a D19](decisoes.md)

## 3. Modelo e adaptação

- **Modelo-base:** Qwen3-4B-Instruct-2507 (Apache-2.0), conversão `mlx-community/Qwen3-4B-Instruct-2507-4bit`,
  revisão `50d4277`, pesos em 4 bits congelados. Apple M5 com 16 GiB, MLX 0.32.4 / MLX-LM 0.32.2.
- **Extrator (LoRA-04):** rank 8 nas projeções de atenção e MLP das últimas 4 camadas (1.835.008 parâmetros
  treináveis), checkpoint escolhido pelo F1 de extração na validação.
  [Execução e hashes](../evidencias/lora04/execucao_treino.json) · [Seleção](../evidencias/lora04/selecao_checkpoint.json)
- **Extrator em português:** continuação bilíngue do LoRA com falas traduzidas; o protótipo usa o perfil do passo 700.
  [Protocolo e perfis](classificacao-piloto-pt.md)
- **Avaliador v1:** LoRA rank 8 nas projeções Q e V de oito camadas, 60 passos, taxa de aprendizagem 0,00003, máscara do
  prompt e contexto de treino de 8.192 tokens. O checkpoint do passo 60 foi escolhido pela menor perda por token do
  alvo em 15 diálogos de validação, critério fixado antes do treino.
  [Protocolo](../evidencias/avaliador_feedback/lora_v1/protocolo-inicial.json) ·
  [Seleção e hashes](../evidencias/avaliador_feedback/lora_v1/selecao.json)
- **Avaliador v2:** novo treino com 160 diálogos diversificados. A regra de escolha foi fixada antes do treino e
  troca a perda pelo número de critérios iguais à referência, com a restrição de zero falsas omissões críticas.
  [Protocolo](../evidencias/avaliador_feedback/lora_v2_validacao/protocolo-inicial.json) ·
  [Configuração](../src/configs/lora_feedback_v2.yaml)
- **Transcrição:** Whisper large-v3-turbo (MIT), sem ajuste.

## 4. Dados

- **MediTOD** `raw_data/`, commit `0b7a87c`, conferido por SHA-256; anotações sem licença identificada (D6). Amostra =
  fala do médico + duas falas anteriores; alvo = atos `inquire`. Partição 80/10/10 por grupos de diálogos com conteúdo
  idêntico (18 pares duplicados, 213 grupos): 8.940 / 1.143 / 1.014 falas.
  [Manifesto](../evidencias/manifesto_dados.json) · [IDs por partição](../evidencias/splits_dialogos.json)
- **Português:** subconjuntos do MediTOD traduzidos com os mesmos alvos CMAS (hipótese da decisão D10) e diálogos
  simulados escritos em português para o piloto de classificação. [Piloto em português](classificacao-piloto-pt.md)
- **Avaliador v1:** diálogos fictícios do roteiro respiratório, partidos por família de caso em 60 para treino, 15 para
  validação e 30 para teste. Os alvos foram gerados com assistência de IA e **não têm revisão humana**.
- **Avaliador v2:** gerador `motor.feedback_cases`, em que cada formulação do estudante e cada componente da fala da
  pessoa pertencem a uma única partição: 160 diálogos de treino, 40 de validação e 40 de teste.
  [Conjunto v2](avaliador-feedback.md#conjunto-diversificado-v2)

Dados, traduções, previsões e adaptadores ficam fora do repositório (D6). O repositório traz código, configurações,
IDs, estatísticas agregadas e logs sem texto do corpus.

## 5. Experimentos

Todos os sistemas de cada comparação usam as mesmas amostras, o mesmo prompt, temperatura 0 e o mesmo parser. Saída
inválida conta como erro: não há conserto de JSON nem nova geração.

| Comparação | Baselines | Protocolo |
|---|---|---|
| Extração CMAS em inglês | B0 (regras léxicas) e B1 (Qwen sem adaptador) | Partição de teste completa, fora de treino e de escolha |
| Extração em português | LoRA-04 com o dicionário v4 | Validação do piloto com 8 diálogos e 32 perguntas |
| Avaliador v1 | Regras do roteiro e Qwen base | 30 diálogos de teste, avaliados uma vez após a escolha |
| Avaliador v2 | Regras do roteiro | Validação de 40 diálogos; teste reservado até congelar o checkpoint |

Registro completo das execuções em [`experimentos.md`](experimentos.md).

## 6. Aplicação

O protótipo roda localmente, sem serviço pago.

- **CLI:** `motor.anamnese` recebe a transcrição revisada (texto ou JSON com papéis) e o roteiro, e devolve a
  classificação; `motor.feedback` recebe a classificação e a rubrica e devolve a devolutiva.
- **API HTTP local** (FastAPI): `POST /extract` extrai os atos de uma fala com o LoRA-04; `POST /feedback` recebe o JSON
  de classificação e devolve a devolutiva do avaliador. Roteiro e rubrica vêm do registro de casos ou, juntos, da
  requisição. A falha do avaliador retorna HTTP 500 com o motivo e a cobertura do roteiro, e o avaliador é escolhido
  por um perfil versionado (D19). O perfil padrão usa o modelo base, porque nenhum adaptador de feedback foi aprovado
  em teste com revisão humana.

Comandos em [`E3-aplicacao.md`](E3-aplicacao.md#como-executar), [`avaliador-feedback.md`](avaliador-feedback.md) e
[`src/README.md`](../src/README.md).

## 7. Resultados

### Extração CMAS, teste completo em inglês (1.014 falas)

| Sistema | F1 ato | F1 item | F1 atributo | JSON válido | Acerto exato | s/fala |
|---|---:|---:|---:|---:|---:|---:|
| B0 · regras | 0,134 | 0,182 | 0,070 | 100,0% | 14,5% | 0,001 |
| B1 · Qwen sem adaptador | 0,002 | 0,125 | 0,010 | 87,5% | 4,6% | 2,793 |
| LoRA-04 | 0,521 | 0,634 | 0,372 | 99,5% | 56,3% | 1,887 |

[B0](../evidencias/teste_completo/metricas_b0.json) · [B1](../evidencias/teste_completo/metricas_b1.json) ·
[LoRA-04](../evidencias/teste_completo/metricas_lora04.json)

### Extração em português, validação do piloto (8 diálogos, 32 perguntas)

O perfil bilíngue padronizado acertou 32/32 perguntas por inteiro (F1 de conceito e de atributo de 1,000), ante 10/32
do LoRA-04 com o dicionário v4 (F1 0,467 e 0,286). O piloto orientou a construção das regras e a escolha do perfil,
então mede o efeito combinado do ajuste bilíngue e do tratamento de contexto, não um teste cego. Na rodada com 3.000
exemplos traduzidos, o passo 1.000 alcançou F1 de conceito de 0,608 e de atributo de 0,424 em 361 falas traduzidas.
[Comparação](experimentos.md#cmas-padronizado-e-lora-04-com-o-dicionário-v4) ·
[Rodada de 3.000 exemplos](../evidencias/classificacao_piloto/validacao_cmas_pt_3000.json)

### Avaliador v1, 30 diálogos de teste (330 julgamentos)

| Sistema | Saídas completas | Critérios iguais à referência | Omissões críticas detectadas | Falsas omissões críticas |
|---|---:|---:|---:|---:|
| Regras do roteiro | 30/30 | 135/330 | 0/11 | 0 |
| Qwen base | 17/30 | 197/330 | 1/11 | 0 |
| Qwen com LoRA v1 | 30/30 | 297/330 | 11/11 | 0 |

A geração dos 30 diálogos levou 1.194 s com o LoRA e 1.123 s com o modelo base, em lotes de 8.
[Métricas](../evidencias/avaliador_feedback/lora_v1/comparacao_teste_assistido.json) ·
[Relatório da rodada](../evidencias/avaliador_feedback/lora_v1/RELATORIO.md)

### Avaliador v2, validação (40 diálogos, 440 julgamentos)

| Sistema | Saídas completas | Critérios iguais à referência | Omissões críticas detectadas | Falsas omissões |
|---|---:|---:|---:|---:|
| Regras do roteiro | 40/40 | 145/440 | 0/16 | 42/85 |
| LoRA v2, passo 80 | 25/40 | 338/440 | 14/16 | 22/100 |
| LoRA v2, passo 160 | 28/40 | 347/440 | 15/16 | 16/96 |

Nenhum sistema marcou falsa omissão crítica. O passo 240 ainda não foi medido, porque a validação ficou sem memória de
vídeo no Metal, e o teste só será aberto depois da escolha do checkpoint. Estes números não se comparam direto com os do
v1: o conjunto é outro, com redações ausentes do treino, e as guardas mudaram.
[Métricas por checkpoint](../evidencias/avaliador_feedback/lora_v2_validacao/) ·
[Guardas v2](../evidencias/avaliador_feedback/guardas_v2.json)

## 8. Análise de falhas

- **Colapso para lista vazia.** A primeira adaptação (LoRA-02, 40 passos) respondeu `[]` em todas as falas. Os poucos
  alvos vazios deslocaram a decisão do primeiro token para `[]` no início do treino. No LoRA-03 e no LoRA-04, o passo
  200 repetiu o colapso nas 80 falas de validação com perda baixa. A correção foi treinar mais e escolher o checkpoint
  pela extração na validação, nunca pela perda nem pelo último passo.
  [Diagnóstico](../evidencias/diagnostico_colapso/) · [`E2-modelo-dados.md`](E2-modelo-dados.md), seções 6.5 a 6.7
- **Formato do modelo sem ajuste.** O B1 errou o formato em 12,5% das falas e quase nunca acertou o ato completo. No
  avaliador, o Qwen base deixou 13 de 30 saídas incompletas e detectou 1 das 11 omissões críticas.
- **Perguntas compostas.** No ensaio do `POST /extract`, uma pergunta sobre frequência e duração de cefaleia, náusea e
  fotofobia recuperou só `headache` e `frequency check`.
- **Redação nova no avaliador.** Uma prova com quatro entrevistas escritas fora do modelo de geração mostrou que o LoRA
  v1 não generaliza para outras redações. Isso motivou o conjunto diversificado v2.
- **Guardas de evidência.** Antes da revisão, as guardas aceitavam 9 de 20 perguntas de início válidas no teste v2 e
  aceitavam o tempo de outro sintoma como tempo da tosse em 4 casos. Depois, foram 16/20 e 0. As oito rejeições
  restantes vêm de perguntas sem sujeito logo depois de a pessoa falar de outro sintoma, e seguem para revisão.
- **Saídas incompletas no v2.** No passo 160, 12 de 40 saídas foram parciais e vão para revisão.
- **Memória.** Com o classificador e o avaliador carregados juntos, ou com pouca memória livre, o Metal falhou durante a
  geração do avaliador e a API retornou 500 `falha_avaliador`. Medido sozinho, o prompt do exemplo teve 2.624 tokens e
  pico de 2,99 GiB no MLX. `API_ENDPOINTS` permite servir só um dos endpoints.

## 9. Limitações e uso responsável

- **Finalidade educacional.** Não oferece diagnóstico, prescrição nem conduta, e não é apoio à decisão clínica. O
  feedback deve ser revisado pelo professor antes do uso no ensino.
- **Sem validação humana.** As referências do avaliador foram geradas com assistência de IA e não foram revisadas por
  preceptores. A rubrica respiratória e as prioridades dos critérios são provisórias. Não houve teste de tarefa com um
  representante do público-alvo nem medida de eficácia pedagógica.
- **Teste do avaliador pequeno.** O teste v1 tem 10 famílias de caso, e 22 de 183 falas do estudante repetem o texto de
  uma fala do treino. O teste v2 ainda não foi medido.
- **Idioma.** O extrator foi ajustado em inglês e em traduções; o desempenho em anamneses reais em português é
  desconhecido até ser medido. A validação do piloto em português orientou o próprio perfil.
- **Áudio.** A demonstração parte da transcrição revisada; a transcrição automática e a latência do fluxo completo não
  foram medidas.
- **Erro do modelo não vira acusação.** Saída inválida, transcrição incompleta ou falante indefinido geram avaliação
  inconclusiva ou pedido de revisão, nunca "o estudante não perguntou".
- **Privacidade e licenças.** Gravações de pacientes reais exigem consentimento e autorização; áudio e transcrição são
  processados localmente e não são versionados. Dados do MediTOD, traduções, previsões e adaptadores ficam fora do
  repositório (D6).
- **Custo.** Execução local em um Apple M5 de 16 GiB, sem serviço pago. A extração leva cerca de 1,9 s por fala, e a
  avaliação dos 30 diálogos do teste v1 levou cerca de 20 min em lote.

## 10. Como reproduzir e obter os pesos

Os pesos-base são públicos no Hugging Face. Os adaptadores não são distribuídos (D6): os comandos de treino, as
configurações e os hashes permitem reconstruí-los e conferi-los. Passo a passo no [README](../README.md#como-executar),
em [`src/README.md`](../src/README.md), em [`classificacao-piloto-pt.md`](classificacao-piloto-pt.md) e em
[`avaliador-feedback.md`](avaliador-feedback.md).

## 11. Referências

As referências completas estão no [README](../README.md#referências) e em [`referencias.bib`](../referencias.bib).
Principais:

- Saley, V. V. et al. (2024). MediTOD: An English Dialogue Dataset for Medical History Taking with Comprehensive
  Annotations. *EMNLP*. https://doi.org/10.18653/v1/2024.emnlp-main.936
- Fareez, F. et al. (2022). A dataset of simulated patient-physician medical interviews with a focus on respiratory
  cases. *Scientific Data*, 9, 313. https://doi.org/10.1038/s41597-022-01423-1
- Hu, E. J. et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*. https://arxiv.org/abs/2106.09685
- Dettmers, T. et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. *NeurIPS*. https://arxiv.org/abs/2305.14314
- Qwen Team. (2025). Qwen3 Technical Report. https://arxiv.org/abs/2505.09388
- Radford, A. et al. (2023). Robust Speech Recognition via Large-Scale Weak Supervision. *ICML*.
  https://arxiv.org/abs/2212.04356
- Bastos e Castro, M. A. et al. (2021). The Use of Feedback in Improving the Knowledge, Attitudes and Skills of Medical
  Students. *Medical Science Educator*, 31, 2093–2104. https://doi.org/10.1007/s40670-021-01443-3
- van de Ridder, J. M. M. et al. (2015). Variables that affect the process and outcome of feedback, relevant for medical
  training: a meta-review. *Medical Education*, 49, 658–673. https://doi.org/10.1111/medu.12744
