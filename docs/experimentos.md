# Registro de experimentos

> Documente cada execução relevante: data, configuração, hiperparâmetros, dados usados,
> métricas obtidas e observações. Isso fundamenta as seções de resultados da E2, E3 e E4.

As tabelas de baseline e fine-tuning usam o mesmo holdout diagnóstico: 24 falas do médico em inglês, da partição de teste
(4 sem ato, 8 com atributo, 12 outras), SHA-256 `1699057205767186c67020b5dd682c79d0c1305140cac921cd16c756c3725283`,
definido em `evidencias/manifesto_dados.json`. Métricas: F1 micro por conjunto exato (ato = categoria + valor +
atributos; item = categoria + valor; atributo = categoria + valor + atributo), validade de JSON e acerto exato por fala.
Saída inválida conta os atos esperados como falsos negativos. O holdout foi inspecionado no diagnóstico do
experimento 01; **não é teste cego**. A comparação final usa a partição de teste completa (última tabela), que não participou de nenhuma escolha.

## Baseline

| Data | Descrição | Configuração | Métricas | Observações |
|---|---|---|---|---|
| 03/11/2026 | B0 · regras | Vocabulário de valores dos rótulos das 8.940 falas de treino + padrões regex para 5 atributos; busca na fala atual | F1 ato 0,061 · item 0,121 · atributo 0,167 · JSON 100% · exato 12,5% · 0,001 s/fala | `evidencias/metricas_b0.json`. Previsões idênticas ao reexecutar |
| 03/11/2026 | B1 · Qwen3-4B-Instruct-2507 4-bit sem adaptador (exp. 01) | Prompt zero-shot com o vocabulário CMAS, histórico de 2 falas, temperatura 0, 192 tokens, parser estrito | F1 ato 0,000 · item 0,098 · atributo 0,000 · JSON 75% · exato 8,3% · 1,47 s/fala | Template comunitário. `evidencias/experimento_01_template_original/metricas_b1.json` |
| 03/11/2026 | B1 · mesmo modelo, template oficial (exp. 02) | Igual ao anterior, com o template oficial do Instruct-2507 | F1 ato 0,000 · item 0,098 · atributo 0,000 · JSON 75% · exato 8,3% · 1,41 s/fala | `evidencias/metricas_b1.json`. Das 6 saídas inválidas, 5 usam atributo fora do vocabulário e 1 foi truncada em 192 tokens; o modelo lista até 15 atributos por ato |

## Versões ajustadas (fine-tuning)

| Data | Descrição | Hiperparâmetros | Dados | Métricas | Observações |
|---|---|---|---|---|---|
| 03/11/2026 | LoRA-01 · template comunitário | LoRA rank 8, scale 16, dropout 0, últimas 4 camadas (q/k/v/o/gate/up/down), Adam lr 1e-4, 40 passos, lote 1, max 512 tokens, prompt mascarado, semente 42 | Piloto: 256 treino / 16 validação (filtro de 512 tokens) | JSON 0% (24/24 inválidas) · F1 0,000 em todas as unidades · perda de validação 5,930 → 0,450 | O template inseria `<think>…</think>` no alvo; depois do bloco, as 24 respostas eram `[]`. `evidencias/experimento_01_template_original/` |
| 03/11/2026 | LoRA-02 · template oficial | Iguais aos do LoRA-01 | Mesmos IDs do piloto (`src/configs/piloto_ids.json`) | F1 ato/item/atributo 0,000 · JSON 100% · exato 16,7% · 0,32 s/fala · perda de validação 2,980 → 0,510 · 22,3 s de treino · pico RSS 2,36 GiB | Respondeu `[]` nas 24 falas: os 4 acertos são as falas sem ato. Resultado negativo para extração. `evidencias/execucao_treino.json`, `evidencias/metricas_lora.json` |
| 22/11/2026 | Diagnóstico do colapso | Reprodução do LoRA-02; treino igual sem alvos vazios; treino igual com 400 passos | Mesmos IDs do piloto | Respostas vazias em falas com pergunta (validação, 97 falas): 100% / 0% / 3% | Causa: alvos vazios deslocam o 1º token para `[]`; 40 passos param no pico. `evidencias/diagnostico_colapso/` |
| 22/11/2026 | LoRA-03 · correção mínima | Iguais ao LoRA-02, mas 400 passos e checkpoints a cada 50 (`src/configs/lora03.yaml`) | Mesmos IDs do piloto | Validação (80 falas): melhor passo 250, F1 item 0,395. Holdout: F1 ato 0,143 · item 0,238 · atributo 0,000 · JSON 100% · exato 25,0% | O passo 200 voltou a responder vazio em todas as falas da validação. `evidencias/lora03/` |
| 22/11/2026 | LoRA-04 · correção final | 16 camadas, rank 16, scale 10, dropout 0,05, Adam lr 1e-4 com aquecimento de 50 passos e decaimento cosseno, 800 passos, checkpoints a cada 100 (`src/configs/lora04.yaml`) | 1.000 treino (12,7% vazios) / 32 validação | Validação: melhor passo 600, F1 item 0,589. Holdout: ato 0,439 · item 0,683 · atributo 0,400 · exato 50,0%. **Teste completo (1.014): ato 0,521 · item 0,634 · atributo 0,372 · JSON 99,5% · exato 56,3% · 1,89 s/fala** | 14,7M parâmetros treináveis; 2.382 s; pico RSS 2,58 GiB. `evidencias/lora04/`, `evidencias/teste_completo/` |

## Partição de teste completa

| Data | Sistema | Métricas (1.014 falas) | Observações |
|---|---|---|---|
| 22/11/2026 | B0 · regras | F1 ato 0,134 · item 0,182 · atributo 0,070 · JSON 100% · exato 14,5% | `evidencias/teste_completo/metricas_b0.json` |
| 22/11/2026 | B1 · Qwen sem adaptador | F1 ato 0,002 · item 0,125 · atributo 0,010 · JSON 87,5% · exato 4,6% · 2,79 s/fala | 127 saídas inválidas (89 com atributo fora do vocabulário, 23 fora de JSON estrito, 15 com categoria inválida); 5.937 atributos a mais |
| 22/11/2026 | LoRA-04 (passo 600) | F1 ato 0,521 · item 0,634 · atributo 0,372 · JSON 99,5% · exato 56,3% | Atribuiu investigação a 36 de 137 falas sem pergunta; vazio em 8 de 877 falas com pergunta |

## Classificação por tipo de fala em português

Em 27/11/2026, a regressão logística com TF‑IDF foi ajustada em 12 diálogos simulados em português e o limiar de
0,30 foi escolhido em 6 diálogos de validação. Nos 8 diálogos de teste (92 falas), obteve F1 macro **0,981** e
cobertura **98,9%**, ante F1 macro **0,973** e cobertura **100%** para as regras. Houve uma pergunta classificada
como relato e um relato classificado como inconclusivo. Os rótulos foram definidos na autoria dos exemplos e a
revisão humana independente está pendente. [Ajuste](../evidencias/classificador_pt/ajuste.json) · [Teste simulado](../evidencias/classificador_pt/teste_simulado.json)

Na triagem de 50 erros do LoRA-04, selecionados de 180 falas da validação, 14 divergências foram
atribuídas a variações de vocabulário ou formato e 12 à necessidade de conferir a referência. Outros
erros envolveram atributos, contexto, perguntas com múltiplos atos e conceitos trocados. Esses resultados
orientam a revisão das anotações e a amostragem do treino. A métrica principal ainda usa correspondência
exata. [Auditoria de validação](../evidencias/classificador_pt/auditoria_lora04.json)

## Classificação por trecho com diálogos contrastantes

Em 29/11/2026, o candidato foi ajustado em **416 trechos de 40 diálogos de treino**. O corte de
0,30 foi selecionado em 12 diálogos de validação. A validação recuperou as 25 falas com pergunta do
estudante e encaminhou zero das 24 falas sem pergunta. A comparação usou **16 diálogos novos**,
com 128 falas e 161 trechos. Os diálogos são simulados em português brasileiro e os rótulos de autoria
seguem provisórios até revisão humana independente. [Ajuste](../evidencias/classificador_trechos_pt/ajuste.json)

| Sistema | F1 macro por fala | Acertos | Cobertura por fala | Perguntas do estudante encaminhadas | Falas do estudante sem pergunta encaminhadas |
|---|---:|---:|---:|---:|---:|
| Classificador por fala | 0,843 | 108/128 | 96,9% | 34/36 | 0/35 |
| Regras | 0,819 | 108/128 | 100% | 29/36 | 0/35 |
| Classificador por trecho | **0,955** | **122/128** | 95,3% | **36/36** | **0/35** |

O candidato acertou os **161 limites**, rotulou corretamente **149 dos 161 trechos** e passou nos
**12 casos críticos**. Recuperou **15/15 perguntas indiretas** do estudante. Nas 30 falas mistas,
acertou todos os tipos e limites em 24 e obteve F1 de 0,900 por trecho. Dos 12 trechos divergentes,
10 ficaram inconclusivos e dois enunciados organizacionais do paciente foram rotulados como relatos.
Por exemplo, “Deixa eu ajeitar a mochila” saiu como relato espontâneo. [Comparação e critérios de aceite](../evidencias/classificador_trechos_pt/teste_simulado.json)

O candidato atendeu aos critérios de roteamento daquele ensaio. O comparativo mede o encaminhamento de perguntas ao CMAS.
A próxima avaliação deve medir se o extrator preserva o conceito e os atributos quando recebe apenas
o trecho da pergunta, incluindo referências a trechos anteriores da fala.

## Efeito do recorte e do histórico na extração CMAS

O LoRA-04 foi avaliado em **60 perguntas simuladas em português**, com 36 perguntas dos 16 diálogos
do teste por trecho e 24 casos de contraste. Vinte perguntas estavam dentro de falas mistas. Os
limites e os rótulos de referência foram fixados antes da inferência e são provisórios. As três
condições usaram os mesmos pesos, prompt, decodificação gulosa e parser estrito. A segunda condição
isola o recorte e mantém as duas falas anteriores. A terceira usa os dois trechos anteriores e pode
incluir um trecho da própria fala antes da pergunta. [Métricas e manifesto](../evidencias/cmas_trechos/metricas_lora04.json)

| Entrada | F1 categoria + conceito | F1 categoria + conceito + atributo | F1 ato completo | Acertos exatos |
|---|---:|---:|---:|---:|
| Fala inteira e histórico por fala | 0,432 | 0,313 | 0,306 | 18/60 |
| Trecho e histórico por fala | **0,541** | 0,449 | 0,432 | **25/60** |
| Trecho e histórico por trecho | 0,527 | **0,454** | **0,436** | **25/60** |

Nas **20 falas mistas**, o F1 de categoria e conceito foi de **0,300** para **0,600** com o recorte
e o mesmo histórico. O F1 de atributos subiu de **0,270** para **0,615** e os acertos exatos passaram
de **5 para 12**. O recorte com histórico por fala acrescentou sete acertos exatos sem perder
nenhum dos acertos da fala inteira. O histórico por trecho acrescentou nove e perdeu dois em relação
à fala inteira. Cada condição retornou 59 saídas válidas em 60. No conjunto dos 16 diálogos, com apenas
duas perguntas em falas mistas, as três condições empataram em nove acertos exatos.

Ao perguntar se a tosse ficou mais forte ou mais fraca, a fala inteira levou o modelo a devolver
catarro e coriza com atributo de início. As duas condições com recorte devolveram `cough` com
`progression check`. Entre as cinco perguntas elípticas do conjunto de contraste, as três condições
empataram em dois acertos exatos. Em uma delas, “Quanto tempo leva pra passar de cada vez?”, o histórico
por trecho trocou falta de ar por dor no peito. O principal ganho observado foi o recorte em falas mistas.


## Piloto brasileiro com revisão independente

A validação de 29/11/2026 usou oito diálogos simulados e 32 perguntas do estudante. O treino do classificador ampliado reuniu 52 diálogos, incluindo 12 exemplos novos de organização, respostas curtas, pedidos indiretos, falas mistas e perguntas citadas. A validação mede tipos e encaminhamento por limite exato de trecho. O limiar selecionado foi 0,30. [Ajuste](../evidencias/classificacao_piloto/ajuste_tipo.json) · [Validação de tipos](../evidencias/classificacao_piloto/validacao_tipos.json)

| Classificador | F1 macro por trecho | Cobertura por trecho | Precisão do encaminhamento | Recall do encaminhamento | Casos críticos |
|---|---:|---:|---:|---:|---:|
| Referência | 0,780 | 90,4% | 100% | 100% | 19/19 |
| Ampliado | 0,829 | 91,6% | 100% | 100% | 19/19 |

O candidato melhorou na validação e ficou abaixo da meta proposta de F1 macro de 0,90. A falha de limite em uma resposta com duas frases também afetou a cobertura. As verificações críticas passaram com os dois classificadores, incluindo preservação de sentidos em texto, intervalos no original, falante indefinido e saída CMAS inválida. O teste final de 24 diálogos e 100 perguntas está reservado para as duas anotações humanas independentes e a conciliação.

A preparação selecionou 1.000 trechos de 169 diálogos, com 200 alvos vazios, 50 exemplos com vários atos e 300 exemplos com atributos. Os ajustes pareados usam os mesmos exemplos, ordem, rótulos e validação de perda. A receita mantém 800 passos, lote unitário e o limite de 512 tokens do LoRA-04. A rodada em inglês concluiu os 800 passos e gravou oito checkpoints. [Preparação em inglês](../evidencias/classificacao_piloto/preparacao_ingles.json) · [Treino em inglês](../evidencias/classificacao_piloto/treino_ingles.json)

A preparação bilíngue traduziu 500 dos alvos de treino e seus contextos, com 1.411 falas alinhadas e 117 conferidas individualmente. Oito falas sem tradução automática foram recuperadas na conferência. A rodada usa 500 alvos em cada idioma e a mesma referência em inglês para a perda de validação. [Preparação bilíngue](../evidencias/classificacao_piloto/preparacao_bilingue.json) · [Resumo da tradução](../evidencias/classificacao_piloto/traducao_meditod.json) · [Protocolo reproduzível](classificacao-piloto-pt.md)


### Contexto CMAS na validação exploratória

O LoRA-04 processou 49 entradas distintas para comparar os três modos nos mesmos oito diálogos. Todos os modos encaminharam 32 perguntas e retornaram 32 saídas válidas. O contexto das duas falas anteriores ganhou um acerto de atributo e dois acertos exatos sobre o contexto sequencial por trecho. A alternativa de referência na mesma fala perdeu um acerto de conceito no recorte contextual e acrescentou um falso positivo no conjunto. O contexto principal foi mantido. [Métricas da execução exploratória](../evidencias/classificacao_piloto/validacao_lora04_pre_revisao.json)

| Classificador e contexto CMAS | F1 exato de conceito | F1 exato de atributo | F1 de conceito com equivalências | F1 de atributo com equivalências | Acerto exato |
|---|---:|---:|---:|---:|---:|
| Referência e dois trechos anteriores | 0,233 | 0,163 | 0,400 | 0,245 | 6/32 |
| Ampliado e duas falas anteriores | 0,233 | 0,204 | 0,400 | 0,286 | 8/32 |
| Ampliado com referência da própria fala | 0,200 | 0,163 | 0,367 | 0,245 | 7/32 |

A saída ficou abaixo das metas de conceito e atributo. A revisão de código posterior corrigiu a composição do recorte de perguntas indiretas e o uso do papel original na entrada de avaliação. O ensaio acima usa diálogos de validação com papéis já marcados e contém as métricas globais da execução exploratória. O protocolo atual regerá a comparação pareada e a decisão de aceite. [Protocolo reproduzível](classificacao-piloto-pt.md)

### Comparação pareada dos ajustes LoRA na validação

As duas rodadas concluíram os 800 passos. A comparação avaliou o LoRA-04 e oito checkpoints de cada ajuste nos mesmos oito diálogos brasileiros simulados, com 32 perguntas do estudante. A tabela usa o mesmo classificador de tipos ampliado para os três modelos. Para os ajustes, a seleção priorizou a taxa mínima de saídas válidas, seguida pelo F1 exato de atributo e de conceito. [Resultados e hashes](../evidencias/classificacao_piloto/validacao_pareada.json) · [Treino em inglês](../evidencias/classificacao_piloto/treino_ingles.json) · [Treino bilíngue](../evidencias/classificacao_piloto/treino_bilingue.json)

| Sistema | Passo | Contexto selecionado | F1 conceito exato | F1 atributo exato | F1 conceito com equivalências | F1 atributo com equivalências | Acertos exatos | Saídas válidas |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| LoRA-04 | 600 | Duas falas anteriores | 0,233 | 0,204 | 0,400 | 0,286 | 8/32 | 32/32 |
| Inglês balanceado | 600 | Referente na mesma fala | 0,100 | 0,043 | 0,400 | 0,213 | 4/32 | 32/32 |
| Bilíngue | 700 | Referente na mesma fala | 0,441 | 0,408 | 0,542 | 0,408 | 13/32 | 32/32 |

Com as duas falas anteriores como contexto para todos os modelos, o checkpoint bilíngue de 700 passos já superou o LoRA-04 em conceito (0,407 ante 0,233), atributo (0,367 ante 0,204) e acerto exato (12 ante 8). A alternativa que recupera o referente no trecho anterior da própria fala acrescentou um acerto exato no modelo bilíngue. A validação selecionou esse contexto para os dois novos ajustes. O LoRA-04 manteve o contexto das duas falas anteriores.

O bilíngue obteve os melhores resultados de extração nessa validação e ficou abaixo das metas propostas de F1 exato de 0,70 em conceito e 0,60 em atributo. Os 24 diálogos do teste final seguem reservados até as duas revisões humanas e a conciliação. [Protocolo do teste](classificacao-piloto-pt.md)

### Equivalências e contexto da mesma fala no bilíngue

A ablação reproduziu o resultado de referência do checkpoint de 700 passos e avaliou quatro condições nos mesmos oito diálogos e 32 perguntas da validação. A versão 2 do dicionário cobre `palpitation` e `palpitations`, `taste of bitterness` e `bitter taste`, e `coffee` e `coffee consumption` somente na categoria `habit`. O dicionário conserva a saída bruta e normaliza valores ao medir equivalências ou ao associar atos ao roteiro. [Métricas e hashes](../evidencias/classificacao_piloto/ablacao_bilingue_700_v2.json) · [Dicionário v2](../src/configs/cmas_equivalencias_v2.json)

| Condição | F1 conceito exato | F1 atributo exato | F1 conceito com equivalências | F1 atributo com equivalências | Acertos com equivalências |
|---|---:|---:|---:|---:|---:|
| Referência v1 | 0,441 | 0,408 | 0,542 | 0,408 | 13/32 |
| Só equivalências v2 | 0,441 | 0,408 | 0,712 | 0,531 | 17/32 |
| Só contexto v2 | 0,475 | 0,449 | 0,576 | 0,449 | 14/32 |
| Equivalências e contexto v2 | 0,475 | 0,449 | 0,746 | 0,571 | 18/32 |

O contexto revisado passou a incluir o trecho anterior em “E dura quanto tempo?” após a menção à dormência e em “Quanto tempo durou?” após “Vou anotar a coceira”. O modelo corrigiu a duração da dormência e continuou sem acertar a duração da coceira. Os acertos exatos nas sete perguntas contextuais passaram de dois para três. Os quatro cenários encaminharam 32 perguntas e tiveram 32 saídas válidas. As mudanças foram escolhidas a partir dos erros da validação. O teste final segue reservado para as duas revisões humanas e a conciliação.

Reprodução a partir de `src/`, usando os pesos locais selecionados no relatório pareado:

```sh
.venv/bin/python -m motor.cmas_ablation --report artifacts/ablacao_bilingue_700_v2.json
```

### Duração da coceira no checkpoint bilíngue

Com “Vou anotar a coceira” no histórico, o checkpoint de 700 passos devolveu `dyspnea` e `when check` para “Quanto tempo durou?”. Nos ensaios diagnósticos desse diálogo de validação, explicitar a coceira na pergunta em português ainda devolveu `wheez`. “Qual foi a duração da coceira?” acionou `duration check` com conceito respiratório. “How long did the itching last?” recuperou `itch` e ainda marcou `when check`. A pergunta “What was the duration of the itching?” recuperou `itch` e `duration check`. Esse contraste aponta duas dificuldades na resposta original, a associação do termo português ao conceito e a distinção entre duração e início.

O candidato `mesma_fala_duracao` reformula perguntas elípticas de duração quando o trecho anterior da própria fala nomeia um único sintoma reconhecido no dicionário. A versão 3 inclui `itch` entre as equivalências de `itching`. A ablação reproduziu a referência v2 e manteve o checkpoint, o classificador de tipos e o roteamento. A reformulação alterou apenas um prompt na validação e conservou seu histórico. [Resultados e hashes](../evidencias/classificacao_piloto/ablacao_duracao_coceira.json) · [Equivalências v3](../src/configs/cmas_equivalencias_v3.json)

| Condição | F1 conceito com equivalências | F1 atributo com equivalências | Acertos com equivalências |
|---|---:|---:|---:|
| Referência v2 | 0,746 | 0,571 | 18/32 |
| Só equivalência de itch | 0,746 | 0,571 | 18/32 |
| Só reformulação | 0,746 | 0,571 | 18/32 |
| Reformulação e equivalência | 0,780 | 0,612 | 19/32 |

O F1 exato permaneceu em 0,475 para conceito e 0,449 para atributo nas quatro condições. Com a reformulação e as equivalências v3, os acertos nas sete perguntas contextuais passaram de três para quatro. As 32 saídas de cada condição foram válidas. A escolha da reformulação veio dessa mesma validação. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

Reproduza a comparação a partir de `src/` com o mesmo checkpoint local.

```sh
.venv/bin/python -m motor.cmas_duration_ablation --report artifacts/ablacao_duracao_coceira.json
```

### Trocas de conceito com pistas extraídas da pergunta

A referência após a correção da duração da coceira deixou sete conceitos esperados sem correspondência com equivalências. A vista embaçada virou um problema visual genérico em duas perguntas. O despertar na madrugada virou dispneia durante o sono, e a coceira virou chiado nas perguntas de presença e local. O modelo classificou o sabonete novo como medicamento com valor vazio e deixou sem extração a pergunta sobre colírio.

Nos ensaios diagnósticos desse mesmo conjunto, uma pista terminológica em inglês recuperou a vista embaçada, o despertar na madrugada e a presença de coceira. A pergunta de localização da coceira respondeu melhor à reformulação explícita de local. As formulações que explicitaram medicação na forma de colírio e uso de sabonete como exposição permitiram obter as categorias esperadas. O dicionário v4 inclui as formas portuguesas de vista embaçada, despertar no meio da noite e sabonete novo, além de `new soap` em `exposure`.

O modo experimental `conceito_explicito` usa uma segunda tentativa se a primeira extração divergir de um único conceito reconhecido na pergunta ou no referente recuperado da mesma fala. Aceita uma resposta válida com um único ato compatível com a pista e conserva os atributos da primeira tentativa quando ela produziu um ato. A segunda tentativa usa uma pista terminológica ou uma reformulação restrita ao sentido da pergunta. [Resultados e hashes](../evidencias/classificacao_piloto/ablacao_conceitos_bilingue_700.json) · [Dicionário v4](../src/configs/cmas_equivalencias_v4.json)

| Condição | F1 conceito exato | F1 atributo exato | F1 conceito com equivalências | F1 atributo com equivalências | Acertos com equivalências |
|---|---:|---:|---:|---:|---:|
| Referência após a duração da coceira | 0,475 | 0,449 | 0,780 | 0,612 | 19/32 |
| Só dicionário v4 na pontuação | 0,475 | 0,449 | 0,780 | 0,612 | 19/32 |
| Nova tentativa com pontuação v3 | 0,633 | 0,571 | 0,967 | 0,776 | 25/32 |
| Nova tentativa com pontuação v4 | 0,633 | 0,571 | 1,000 | 0,776 | 26/32 |

As duas mudanças recuperaram os sete conceitos esperados que faltavam, com 30 acertos de conceito e nenhuma correspondência indevida após equivalências. As sete respostas alteradas passaram a corresponder integralmente à referência. Os seis desacordos restantes estão nos atributos. O encaminhamento e a validade ficaram em 32/32. As regras foram ajustadas a partir da própria validação, com oito diálogos simulados. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

Para reproduzir a comparação, execute a partir de `src/` com o checkpoint local.

```sh
.venv/bin/python -m motor.cmas_concept_ablation --report artifacts/ablacao_conceitos_bilingue_700.json
```

### Atributos explícitos no checkpoint bilíngue

A reprodução dos oito diálogos com o checkpoint de 700 passos encontrou cinco trocas e um atributo extra. Os ensaios de reformulação recuperaram impacto, características e progressão. Nas perguntas “Faz quanto tempo que isso acontece?” e “Desde quando fica com falta de ar na escada?”, as reformulações conservaram o rótulo genérico de início. Na pergunta “Seu joelho fica inchado depois?”, a referência anota só presença de inchaço. O modelo atribuiu um fator e a reformulação atribuiu localização. A expressão “depois” depende da situação anterior. O caso ficou para conferência naquele ensaio.

| Foco da pergunta | Rótulo extraído | Rótulo esperado |
|---|---|---|
| Efeito do zumbido no trabalho | Fatores | Impacto |
| Presença de inchaço no joelho depois da atividade | Fatores | Sem atributo |
| Tempo decorrido desde que os episódios ocorrem | Início | Duração |
| Desde quando há falta de ar na escada | Início | Desde quando |
| Descrição da falta de ar ao chegar ao segundo andar | Fatores | Características |
| Piora desde o primeiro dia | Fatores | Progressão |

O modo experimental `atributos_explicitos` usa a pergunta original para revisar cinco trocas bem delimitadas em atos de sintoma com apenas um atributo. O trecho por trás da decisão e o ato do modelo antes da revisão continuam disponíveis na saída. A comparação reutilizou as mesmas 55 entradas de inferência e o mesmo dicionário v4. [Métricas, hashes e trechos dos seis desacordos](../evidencias/classificacao_piloto/ablacao_atributos_bilingue_700.json)

| Condição | F1 atributo exato | F1 atributo com equivalências | Acertos com equivalências |
|---|---:|---:|---:|
| Referência com conceitos explícitos | 0,571 | 0,776 | 26/32 |
| Revisão de atributos explícitos | 0,612 | 0,980 | 31/32 |

A revisão acertou os cinco rótulos e deixou um atributo extra. Os 24 atributos esperados e os 30 conceitos de referência foram recuperados com equivalências. O encaminhamento e a validade foram de 32/32 nas duas condições. As regras foram desenhadas com os próprios diálogos de validação. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

Reproduza a comparação a partir de `src/` com o checkpoint local.

```sh
.venv/bin/python -m motor.cmas_attribute_ablation --report artifacts/ablacao_atributos_bilingue_700.json
```

### Presença de inchaço com referência temporal

No diálogo da bicicleta, “Seu joelho fica inchado depois?” verifica se há inchaço em um momento posterior. A referência ao momento vem da conversa sobre pedalar. A pergunta anterior, “A dor piora na subida?”, investiga um fator de piora da dor. “Pedalar piora o inchaço do seu joelho?” seria uma pergunta de fator para o inchaço. “Quando aparece o inchaço no seu joelho?” pediria o momento de aparecimento. No diagnóstico com o mesmo checkpoint, essas perguntas de contraste produziram respectivamente `ana factors check` e `when check`. Mover “depois” para o início ou retirá-lo fez o modelo gerar `location check` para a pergunta de presença.

O modo experimental `presenca_temporal` remove o atributo de fator quando ele é o único atributo de uma checagem de presença de inchaço com “depois” sem complemento. Perguntas com mudança de intensidade, pedidos interrogativos ou um evento nomeado ficam fora da regra. A saída registra o ato original em `atos_cmas_brutos`. [Resultados, hashes e trecho revisado](../evidencias/classificacao_piloto/ablacao_presenca_temporal_700.json)

| Condição | F1 de atributo exato | F1 de atributo com equivalências | Perguntas corretas com equivalências |
|---|---:|---:|---:|
| Referência com atributos explícitos | 0,612 | 0,980 | 31/32 |
| Presença de inchaço situada no tempo | 0,625 | 1,000 | 32/32 |

A ablação reproduziu a referência, reutilizou as mesmas 55 entradas de inferência e alterou apenas o trecho do joelho. As 32 perguntas foram encaminhadas e apresentaram saídas válidas nas duas condições. A regra foi ajustada nesse conjunto de validação. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

Reproduza a comparação a partir de `src/` com o checkpoint local.

```sh
.venv/bin/python -m motor.cmas_attribute_ablation --presenca-temporal   --report artifacts/ablacao_presenca_temporal_700.json
```

### Configuração candidata consolidada do CMAS

O perfil fixa o checkpoint bilíngue de 700 passos, o classificador de tipos ampliado, o dicionário v4 e o modo `presenca_temporal`, que reúne as correções de contexto, conceito e atributo. O LoRA-04 usa o checkpoint de 600 passos com seu contexto de duas falas anteriores. A comparação usa os mesmos oito diálogos, o mesmo encaminhamento e o mesmo dicionário v4 na pontuação com equivalências. Ambos processaram as 32 perguntas com saídas válidas. [Perfil](../src/configs/cmas_candidato_v1.json) · [Métricas e hashes](../evidencias/classificacao_piloto/validacao_cmas_candidato_v1.json)

| Sistema | F1 exato de conceito | F1 exato de atributo | F1 de conceito com equivalências | F1 de atributo com equivalências | Perguntas inteiramente corretas, exato | Perguntas inteiramente corretas, com equivalências |
|---|---:|---:|---:|---:|---:|---:|
| LoRA-04 | 0,233 | 0,204 | 0,467 | 0,286 | 8/32 | 10/32 |
| CMAS candidato | 0,633 | 0,625 | 1,000 | 1,000 | 21/32 | 32/32 |

Os F1 são microagregados. Conceito corresponde ao par categoria–valor. O perfil reproduziu as métricas da última ablação. O dicionário e as regras foram ajustados nestes diálogos de validação. O teste final segue reservado até as duas revisões humanas e a conciliação.

### Auditoria do treino e calibração durante a revisão humana

A auditoria aplicou o filtro original aos 8.940 exemplos da partição de treino do MediTOD. Após o filtro de trecho e o limite de 512 tokens, 5.345 eram elegíveis e 4.345 estavam fora da amostra de 1.000. Dos 3.588 exemplos excluídos pelo filtro de trecho, 3.495 tinham mais de um trecho. O corpus bilíngue incluía 500 exemplos em português. [Contagens e hashes](../evidencias/classificacao_piloto/auditoria_refino_treino.json)

| Atributo | Treino em português | Elegíveis do MediTOD fora da amostra |
|---|---:|---:|
| Duração | 1 | 12 |
| Desde quando | 2 | 4 |
| Impacto | 2 | 4 |
| Características | 14 | 59 |
| Progressão | 8 | 46 |

Foi possível simular sete substituições que elevariam a cobertura de duração de 1 para 8 diálogos distintos, mantendo a quantidade de exemplos, as categorias e a quantidade de exemplos com atributo. As substituições ainda precisam de tradução e conferência do alvo e do contexto. Todos os exemplos elegíveis de `since when check` e `impact check` estão na categoria `medication`. A cobertura desses atributos para `symptom` requer exemplos próprios. A validação de perda em inglês não continha nenhum dos cinco atributos da tabela. [Auditoria de amostragem](../evidencias/classificacao_piloto/auditoria_refino_treino.json)

O classificador de tipos foi recalibrado em memória, com os pesos fixos. Comparei oito diálogos da validação do piloto e 12 da validação anterior, de grupos distintos entre si e do treino. O limiar 0,28 deu o maior F1 macro na validação anterior e recuperou três dos quatro relatos perdidos no piloto, com um falso positivo adicional de relato. Reduzir a 0,26 recuperou o quarto relato, acrescentou outro falso positivo e reduziu o F1 na validação anterior. Ambas as validações conservaram todos os encaminhamentos esperados e nenhum a mais. Os 19 casos críticos passaram. [Grade de limiares](../evidencias/classificacao_piloto/auditoria_refino_treino.json)

| Validação | F1 macro com limiar 0,30 | F1 macro com limiar 0,28 | Perguntas corretamente encaminhadas |
|---|---:|---:|---:|
| Piloto brasileiro | 0,829 | 0,910 | 32/32 |
| Validação anterior por trecho | 0,960 | 0,986 | 25/25 |

Os rastros de entrada do CMAS foram iguais com extrator simulado. A rodada mediu apenas tipos e encaminhamento. O checkpoint, o perfil consolidado e o teste final seguem reservados para a comparação após as revisões e a conciliação.

### Treino com sete trocas de duração e limiar de 0,28

O corpus manteve 1.000 exemplos, com 500 em cada idioma. Sete perguntas do MediTOD sobre duração de sintomas substituíram sete exemplos em português sobre momento ou fator, com a mesma categoria e o mesmo número de atos e atributos. A versão corrigida contém oito perguntas em português sobre duração, de oito diálogos distintos. O treino completou 1.000 passos. A última troca entrou no passo 810, pela ordem reconstruída do MLX-LM e conferida com as 50 contagens acumuladas de tokens. A primeira tentativa foi arquivada após a identificação de uma tradução segmentada em duas partes.

A comparação reavaliou o candidato atual, o efeito isolado do limiar e os dez checkpoints novos nos mesmos oito diálogos. Todos os sistemas encaminharam as 32 perguntas, sem encaminhamentos indevidos. Os perfis abaixo usaram o mesmo contexto `presenca_temporal` e o dicionário v4. [Relatório com os dez checkpoints e hashes](../evidencias/classificacao_piloto/validacao_cmas_duracao_v1.json)

| Sistema | F1 macro de tipos | F1 exato de conceito | F1 exato de atributo | F1 de conceito com equivalências | F1 de atributo com equivalências |
|---|---:|---:|---:|---:|---:|
| Candidato atual, limiar 0,30 | 0,829 | 0,633 | 0,625 | 1,000 | 1,000 |
| Mesmo CMAS, limiar 0,28 | 0,910 | 0,633 | 0,625 | 1,000 | 1,000 |
| Novo CMAS, passo 400, limiar 0,28 | 0,910 | 0,600 | 0,612 | 0,967 | 0,939 |
| Novo CMAS, passo 700, limiar 0,28 | 0,910 | 0,533 | 0,583 | 0,900 | 0,917 |
| Novo CMAS, passo 1.000, limiar 0,28 | 0,910 | 0,567 | 0,571 | 0,900 | 0,898 |

O passo 400 ficou em primeiro entre os checkpoints novos pelo critério de validade e F1 exato de atributo e conceito, com desempate pelo passo mais cedo. O candidato atual e esse checkpoint identificaram o rótulo de duração nas cinco perguntas de referência com a configuração completa e em quatro de cinco com o contexto de duas falas e sem as correções do CMAS. Os dois sistemas retornaram 32 saídas válidas. A versão selecionada para depois da conciliação usa o adaptador atual, de 700 passos, e o limiar de 0,28. A avaliação final segue reservada. [Perfil selecionado](../src/configs/cmas_candidato_limiar_028.json) · [Melhor checkpoint do novo treino](../src/configs/cmas_candidato_duracao_v1.json)

### Diagnóstico das sete trocas de duração

Reproduzi as saídas do candidato de 700 passos com limiar 0,28 e dos checkpoints novos de 400, 700 e 1.000 passos nos mesmos oito diálogos de validação. Os quatro resultados reproduziram as métricas registradas. A auditoria por pergunta ficou em `src/artifacts/classificacao-duracao-v1/auditoria_erros_validacao.json`.

As cinco perguntas de duração dependem de contexto. Quatro retomam um referente em outro trecho da própria fala. As sete inclusões de treino tinham um único trecho alvo. Quatro já nomeavam o sintoma na pergunta, e as três restantes dependiam do histórico de falas. O corpus novo contém um caso anotado de coceira em inglês, com atributo de localização, e nenhum caso anotado de duração da coceira. As trocas retiraram quatro exemplos de momento e três exemplos de fator. O ensaio mede o efeito conjunto das substituições.

| CMAS | Rótulo de duração com duas falas anteriores | Conceito e duração com duas falas anteriores e equivalências | Conceito e duração no candidato completo com equivalências |
|---|---:|---:|---:|
| Candidato atual | 4/5 | 1/5 | 5/5 |
| Novo · 400 | 4/5 | 1/5 | 5/5 |
| Novo · 700 | 4/5 | 1/5 | 5/5 |
| Novo · 1.000 | 4/5 | 1/5 | 5/5 |

A extração direta passou a acertar a duração da coceira nos três checkpoints novos e perdeu o acerto do enjoo. No passo 400, a coceira também ficou correta com o referente na mesma fala. Nos passos 700 e 1.000, o modelo recuperou o referente da coceira nesse contexto e atribuiu momento. A reformulação explícita recuperou duração para a coceira, e a revisão de atributos recuperou a duração das palpitações. A classificação por trecho e o encaminhamento ficaram iguais nos quatro perfis.

O passo 400 perdeu uma correspondência de conceito e uma de atributo com equivalências e acrescentou dois atributos falsos positivos. Os três casos envolveram a categoria do café, o atributo da descrição das palpitações e um atributo indevido no histórico familiar de enjoo. No passo 1.000, os erros de conceito envolveram café, dormência e exposição a sabonete. Os erros de atributo envolveram a troca de referente na dormência, a descrição das palpitações e um atributo indevido na checagem de presença de inchaço. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

### Reformulação da pergunta com referente local

Mantive o adaptador bilíngue de 700 passos, o limiar 0,28 e o corpus original. A comparação nos oito diálogos e 32 perguntas de validação testou duas versões. A primeira inseriu o referente do trecho anterior na pergunta em português, preservando a condição temporal. A segunda manteve a reformulação em inglês quando a regra atual já reconhecia um referente inequívoco. [Métricas e hashes](../evidencias/classificacao_piloto/validacao_referente_duracao.json)

| Versão | F1 exato de conceito | F1 exato de atributo | F1 de conceito com equivalências | F1 de atributo com equivalências | Conceito e duração com equivalências |
|---|---:|---:|---:|---:|---:|
| Perfil atual | 0,633 | 0,625 | 1,000 | 1,000 | 5/5 |
| Referente explícito em português | 0,633 | 0,625 | 0,967 | 0,958 | 4/5 |
| Reformulação existente preservada quando aplicável | 0,633 | 0,625 | 1,000 | 1,000 | 5/5 |

Na primeira variante houve uma regressão na pergunta sobre a duração da coceira. Isolar o trecho anterior também afetou o atributo na pergunta sobre a duração da dor depois da atividade. A segunda variante reproduziu todas as respostas finais, inclusive os 4/5 acertos de conceito e duração antes da revisão de atributos. Todos os perfis encaminharam as mesmas 32 perguntas e retornaram saídas válidas. O perfil atual segue selecionado e o teste final fica para depois das duas revisões humanas e da conciliação.

### Padronização dos nomes emitidos pelo CMAS

O perfil opcional aplica os nomes canônicos do dicionário v4 por categoria depois da extração, preservando os atos originais em `atos_cmas_brutos`. A mesma inferência reproduziu o resultado anterior e foi pontuada antes e depois da padronização. A pontuação exata usou a referência de validação original. [Perfil](../src/configs/cmas_candidato_nomes_v4.json) · [Métricas e hashes](../evidencias/classificacao_piloto/validacao_cmas_nomes_v4.json)

| Nome emitido | Nome padronizado | Conceitos exatos recuperados | Atributos exatos recuperados |
|---|---|---:|---:|
| `dyspnea` | `shortness of breath` | 3 | 3 |
| `palpitation` | `palpitations` | 2 | 2 |
| `itch` | `itching` | 2 | 2 |
| `taste of bitterness` | `bitter taste` | 2 | 2 |
| `coffee` em hábito | `coffee consumption` | 1 | 0 |
| `new soap` em exposição | `soap exposure` | 1 | 0 |

A padronização também uniformizou uma ocorrência de `Itching`. O avaliador de correspondência exata já ignora a caixa. Nos oito diálogos e 32 perguntas, o F1 exato passou de 0,633 para 1,000 em conceito e de 0,625 para 1,000 em atributo. Os atos com equivalências permaneceram iguais por pergunta, com F1 de 1,000 nas duas medidas. As 32 perguntas foram encaminhadas e as 32 saídas foram válidas. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

### CMAS padronizado e LoRA-04 com o dicionário v4

Reexecutei os dois sistemas nos mesmos oito diálogos e 32 perguntas. Usei o classificador compartilhado com limiar 0,28 e apliquei o dicionário v4 à saída de ambos. O LoRA-04 usou o contexto de duas falas anteriores e o candidato usou o contexto `presenca_temporal`. Os dois receberam as mesmas 32 perguntas e retornaram 32 saídas válidas. [Comparação e hashes](../evidencias/classificacao_piloto/validacao_cmas_nomes_v4_vs_lora04.json)

| Sistema | F1 exato de conceito | F1 exato de atributo | F1 de conceito com equivalências | F1 de atributo com equivalências | Perguntas inteiramente corretas |
|---|---:|---:|---:|---:|---:|
| LoRA-04, passo 600 | 0,467 | 0,286 | 0,467 | 0,286 | 10/32 |
| CMAS padronizado, passo 700 | 1,000 | 1,000 | 1,000 | 1,000 | 32/32 |

O F1 exato compara a saída padronizada com as anotações originais. Os nomes da referência já estavam padronizados pelo v4, então a pontuação com equivalências coincidiu com a exata. O teste final segue reservado para depois das duas revisões humanas e da conciliação.

### MediTOD em português ampliado e continuação do LoRA

O corpus reúne 1.200 exemplos de treino. Os 500 novos exemplos em português foram traduzidos localmente com OPUS-MT configurado para português brasileiro. O corpus retém os 500 exemplos em português do ajuste bilíngue anterior e 200 em inglês. A preparação verificou a correspondência dos IDs, os hashes dos originais, números, unidades, negação, alinhamento do trecho e o limite de 512 tokens. A conferência bilíngue pelo assistente corrigiu 26 traduções pontuais e excluiu oito perguntas com possível omissão de ato na fonte. [Contagens e hashes da preparação](../evidencias/classificacao_piloto/preparacao_cmas_pt_expandido.json) · [Modelo de tradução](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-pt)

O ajuste parte do adaptador bilíngue de 700 passos, com LoRA de rank 16 nas últimas 16 camadas, Adam e decaimento cosseno a partir de `3e-5`. A receita percorre os 1.200 exemplos em 600 atualizações de dois exemplos. A seleção usa 160 falas traduzidas de 11 grupos de diálogo e calcula F1 de conceito e atributo, acerto exato, taxa de saídas válidas e falsos positivos em falas sem ato. A comparação no piloto de oito diálogos mantém o mesmo classificador, contexto e dicionário v4 para todos os adaptadores.

As partições de treino, monitoramento da perda e seleção são disjuntas por grupo de diálogo e preservam a partição histórica de teste do MediTOD. Os oito diálogos do piloto já haviam orientado as regras do perfil de referência. A validação com falas traduzidas mede generalização dentro do MediTOD. Os 24 diálogos do teste cego ficam reservados às anotações independentes e à conciliação.

O treino concluiu as 600 atualizações. Comparei seis checkpoints e duas combinações de adaptadores com dois controles. A seleção priorizou a média harmônica dos F1 exatos de conceito e atributo no MediTOD traduzido. Exigiu que ambos atingissem o desempenho do perfil anterior, que a taxa de falsos positivos se mantivesse ou caísse e que o piloto atingisse os pisos já definidos pelo projeto. [Métricas, critérios e hashes](../evidencias/classificacao_piloto/validacao_cmas_pt_expandido.json)

| Adaptador | F1 conceito no MediTOD PT | F1 atributo no MediTOD PT | Acerto exato no MediTOD PT | JSON válido | Falsos positivos | F1 conceito e atributo no piloto |
|---|---:|---:|---:|---:|---:|---:|
| LoRA-04 | 0,454 | 0,250 | 45,0% | 99,4% | 6/34 | 0,633 / 0,531 |
| Perfil anterior, passo 700 | 0,523 | 0,213 | 46,3% | 100% | 5/34 | 1,000 / 1,000 |
| Continuação, passo 500 | 0,523 | 0,337 | 47,5% | 100% | 5/34 | 0,733 / 0,680 |
| Combinação com 25% do passo 200 | 0,548 | 0,264 | 48,8% | 100% | 5/34 | 1,000 / 1,000 |
| Combinação com 50% do passo 400 | 0,532 | 0,289 | 48,8% | 100% | 5/34 | 0,900 / 0,824 |

O passo 500 ficou em primeiro pelo critério de seleção. Seu ganho de atributo foi de 0,124 e o F1 de conceito ficou estável no MediTOD traduzido. Os dois F1 caíram no piloto de desenvolvimento e ficaram acima dos pisos de 0,70 e 0,60. A combinação com 25% do passo 200 preservou o desempenho do perfil anterior no piloto e teve ganho menor em atributos no MediTOD. Na comparação principal, todos os adaptadores usaram a mesma geração em lote com reaproveitamento do prefixo. A execução direta do perfil anterior registrou F1 de conceito 0,532, uma variação de cerca de 0,01 ante a geração usada na seleção.

O perfil selecionado fica em `src/artifacts/cmas-pt-expandido/perfil_selecionado.json` e pode ser carregado com `--cmas-profile`. Os dados traduzidos e os adaptadores permanecem locais.

### Continuação do CMAS com 3.000 exemplos

A nova base reúne 2.550 exemplos em português e 450 em inglês, distribuídos por 171 grupos de diálogo no treino. A preparação acrescentou 1.550 exemplos traduzidos, 480 com atributos CMAS. O treino em português inclui 12 ocorrências de `duration check`, oito de `since when check` e oito de `impact check`. A expansão conservou as 12 ocorrências de duração da rodada anterior. A conferência por amostragem registrou 24 correções bilíngues, 20 normalizações terminológicas e sete ajustes em exemplos reaproveitados. [Manifesto e auditoria](../evidencias/classificacao_piloto/preparacao_cmas_pt_3000.json)

A continuação parte do LoRA bilíngue de 700 passos sobre o mesmo Qwen3-4B quantizado. A receita usa rank 16, lote 2 e 1.500 atualizações, com checkpoints a cada 250 passos. A validação traduzida tem 361 falas de 17 grupos, das quais 207 ficaram fora da seleção anterior. Parte dos grupos já havia servido ao monitoramento de perda de rodadas anteriores. Nesta rodada, treino, perda, seleção e teste histórico do MediTOD são disjuntos por grupo. A pontuação registra também os recortes sem uso na seleção anterior e fora do monitoramento anterior.

O treino concluiu as 1.500 atualizações, com 3.000 exemplos processados em 2h19min. O passo 1.000 foi o único checkpoint novo a atender todos os critérios de seleção. A validação exigiu ganho de F1 de atributo, F1 de conceito estável dentro de 0,01, ao menos 99% de JSON válido, ausência de aumento nos falsos positivos e os pisos do piloto. [Resultados completos, critérios e hashes](../evidencias/classificacao_piloto/validacao_cmas_pt_3000.json)

| Adaptador | F1 de conceito | F1 de atributo | F1 de ato completo | Acerto exato | Falsos positivos | JSON válido |
|---|---:|---:|---:|---:|---:|---:|
| Bilíngue original, passo 700 | 0,557 | 0,233 | 0,457 | 51,8% | 8/60 | 100% |
| Combinação anterior com 25% do passo 200 | 0,568 | 0,270 | 0,477 | 53,2% | 8/60 | 100% |
| Perfil anterior, passo 500 | 0,571 | 0,311 | 0,478 | 54,8% | 8/60 | 100% |
| Novo, passo 250 | 0,548 | 0,290 | 0,470 | 53,7% | 6/60 | 100% |
| Novo, passo 500 | 0,576 | 0,331 | 0,499 | 56,0% | 12/60 | 100% |
| Novo, passo 750 | 0,584 | 0,340 | 0,501 | 56,0% | 11/60 | 100% |
| **Novo, passo 1.000** | **0,608** | **0,424** | **0,537** | **59,3%** | **7/60** | **100%** |
| Novo, passo 1.250 | 0,600 | 0,355 | 0,519 | 57,6% | 9/60 | 100% |
| Novo, passo 1.500 | 0,613 | 0,390 | 0,535 | 58,7% | 9/60 | 100% |

Nas 207 falas que ficaram fora da seleção anterior, o passo 1.000 elevou o F1 de conceito de 0,606 para 0,623 e o de atributo de 0,250 para 0,421. No piloto de oito diálogos, conceito passou de 0,733 para 0,800 e atributo de 0,680 para 0,760 em relação ao perfil anterior. A amostra de validação tem apenas um ato com o atributo de duração, o que limita a leitura desse resultado específico.

O arquivo `src/artifacts/cmas-pt-3000/perfil_selecionado.json` fixa o checkpoint promovido e carrega pela opção `--cmas-profile`. O teste pela interface normal retornou quatro extrações válidas em quatro tentativas. Os dois ZIPs cegos desta rodada foram gerados depois dessa conferência, com o perfil e a seleção identificados pelo hash no manifesto de entrega. Os 24 diálogos do teste humano seguem reservados às duas revisões e à conciliação.

### Revalidação do classificador e comparação sequencial dos perfis

O classificador com limiar 0,28 reproduziu F1 macro de 0,910 nos oito diálogos do piloto e 0,986 nos 12 diálogos da validação anterior. A cobertura foi de 80/83 e 111/112 trechos anotáveis. O encaminhamento acertou as 32 e as 25 perguntas esperadas, sem encaminhamentos indevidos, e os 19 casos críticos passaram. Reduzir a regularização L2 de 0,02 para 0,01 elevou o F1 macro do piloto a 0,961 e reduziu o da validação anterior a 0,980. O resultado manteve o classificador de referência para a comparação. Os casos pendentes de desenvolvimento incluem respostas após uma autorização do estudante e falas do paciente que alternam resposta direta e informação nova.

A variante de duração mantém os pesos do passo 1.000. Em inferência sequencial no exemplo da interface, ela corrigiu a saída de “E quanto tempo durou?” de `when check` para `duration check`, com `cough` preservado. A ablação reutilizou as mesmas entradas e saídas geradas pelo extrator nas duas condições. As quatro extrações da interface foram válidas e as previsões dos oito diálogos de desenvolvimento coincidiram por trecho nas duas condições.

| Perfil na validação sequencial | F1 exato de conceito | F1 exato de atributo | Perguntas exatas | JSON válido |
|---|---:|---:|---:|---:|
| Passo 1.000 com a regra de duração | 0,800 | 0,760 | 24/32 | 32/32 |
| Bilíngue original, passo 700 | 1,000 | 0,958 | 31/32 | 32/32 |
| LoRA-04 | 0,433 | 0,245 | 9/32 | 32/32 |

A comparação mantém o passo 1.000 como candidato com base também nas 361 falas traduzidas da rodada anterior e preserva o passo 700 como controle principal. A auditoria verificou os IDs de grupo disponíveis e a igualdade de texto-alvo normalizado nas partições locais dos três adaptadores. As métricas desta seção vêm apenas das partições de desenvolvimento. O congelamento final aguarda duas fichas independentes, conciliação e revisão do dicionário v4. [Evidência e hashes](../evidencias/classificacao_piloto/refino_avaliacao_perfis.json) · [Comandos do avaliador por perfis](classificacao-piloto-pt.md#comparação-do-candidato-de-3000-exemplos)

### Rodada de atributos na validação nativa em português

A validação de desenvolvimento reúne 24 diálogos fictícios com 120 perguntas clínicas e 24 perguntas de organização. Cada atributo investigado tem 24 ocorrências. A inferência em lotes usou o mesmo classificador, o dicionário v4 e as mesmas transcrições para todos os perfis. O teste cego permaneceu reservado.

| Perfil | F1 exato de conceito | F1 exato de atributo | Perguntas exatas |
|---|---:|---:|---:|
| Bilíngue original, passo 700 | 0,255 | 0,204 | 47/144 |
| Passo 1.000 sem a regra de duração | 0,289 | 0,230 | 50/144 |
| Passo 1.000 com a regra de duração | 0,289 | 0,230 | 50/144 |
| LoRA-04 | 0,186 | 0,145 | 40/144 |

O passo 1.000 ganhou 2,55 pontos de F1 de atributos sobre o passo 700, com limite inferior de −3,36 pontos no IC 95% pareado. Os dois ficaram abaixo dos pisos de conceito e atributos. O passo 1.000 encaminhou corretamente 139 de 144 perguntas, com um encaminhamento indevido. Nos trechos anotados que chegaram ao extrator com limites corretos, o F1 de atributos foi 0,234. Houve 24 falsos negativos em `since when check`. A regra de duração não alterou as previsões neste conjunto.

A conferência das anotações encontrou 79 de 120 atos com conceitos fora do dicionário v4. Por exemplo, “aperto no peito” aparece como `chest tightness` e `chest discomfort`. A referência desta rodada continua fixa. Na seleção dos novos checkpoints, o diagnóstico também mede o rótulo do atributo isolado do conceito para distinguir erros de extração de diferenças de nomenclatura. O aceite continua usando o F1 exato.

A base da próxima rodada conserva 3.000 linhas, com 2.550 em português, 450 em inglês, 475 alvos vazios e 94 exemplos de múltiplos atos. As 150 substituições acrescentam 30 novos exemplos escritos em português por atributo-alvo. A preparação registra os grupos, os hashes e a distribuição dos exemplos retirados. [Resultados e preparação](../evidencias/classificacao_piloto/otimizacao_nativa_r1.json) · [Reprodução](classificacao-piloto-pt.md#rodada-de-otimização-dos-atributos)

O treino percorreu os 1.500 passos e os seis checkpoints foram comparados na mesma validação de desenvolvimento. O passo 1.250 obteve o maior F1 exato de atributos, 0,374 contra 0,204 do passo 700, um ganho de 17,02 pontos. O F1 exato de conceito foi 0,391 contra 0,255 do controle. Nos trechos encaminhados, o F1 ao considerar os rótulos de atributo sem o conceito foi 0,944. A seleção ficou sem um perfil elegível porque os pisos de conceito (0,70) e atributos (0,60) continuaram sem ser atingidos. [Treino, hashes e seleção](../evidencias/classificacao_piloto/otimizacao_nativa_r1_treino.json)

### Comparação diagnóstica com a referência assistida

Com autorização do responsável pelo projeto, a ficha assistida conciliada foi usada como referência diagnóstica nos seus 24 diálogos e 100 perguntas. O passo 1.250 foi escolhido pelos resultados de desenvolvimento antes da inferência nessa referência. Os três perfis usaram o mesmo classificador, o dicionário v4 e inferência em lotes. A execução ficou registrada na mesma trava de transcrição usada pelo avaliador. Uma futura confirmação cega requer diálogos novos e duas anotações humanas independentes.

| Perfil | F1 exato de conceito | F1 exato de atributo | Perguntas exatas |
|---|---:|---:|---:|
| Bilíngue original, passo 700 | 0,196 | 0,171 | 16/100 |
| LoRA-04 | 0,255 | 0,199 | 22/100 |
| Rodada de atributos, passo 1.250 | 0,349 | 0,266 | 28/100 |

O ganho do passo 1.250 em F1 de atributos foi de 9,43 pontos, com IC 95% pareado de −0,91 a +22,00 pontos. Em conceito, a diferença foi de +15,31 pontos e o intervalo foi de +5,80 a +26,68. Todos os perfis encaminharam as 100 perguntas sem encaminhamentos indevidos. O F1 macro de tipos foi 0,858 com o classificador compartilhado. O relato espontâneo obteve F1 de 0,636. No passo 1.250, o F1 de rótulos de atributos nos trechos encaminhados foi 0,755, e 28 dos 99 atos da referência tinham conceitos cobertos pelo v4. Os pisos de conceito, atributos e classificação ficaram pendentes. O passo 700 segue como padrão. [Evidência da avaliação assistida](../evidencias/classificacao_piloto/otimizacao_r1_avaliacao_assistida.json)

### Associação do conceito nas perguntas em português

A primeira versão do perfil de associação foi avaliada em 24 diálogos sintéticos inéditos, com 145 perguntas. O F1 exato de conceito passou de 0,288 no passo 700 para 0,414 no candidato. O F1 de atributo passou de 0,202 para 0,349, uma diferença de 14,69 pontos percentuais, com IC 95% pareado de +8,52 a +20,89. As perguntas exatas aumentaram de 48 para 65. Ambos os perfis tiveram um encaminhamento indevido e uma saída clínica em pergunta sem ato esperado. Os pisos absolutos de conceito, atributos e tipos ficaram pendentes.

A análise encontrou erros quando a pergunta pede um atributo para dois sintomas ou descreve o sintoma com a localização separada da sensação. A versão experimental usa evidências de composição e coordenação e conserva a extração original diante de ambiguidade de escopo. Depois de ajustar a regra com os erros do R2, a versão registrada para o R3 obteve 0,770 de F1 exato de conceito e 0,697 de atributo no R2. Esses números medem o conjunto usado para o ajuste.

O F1 macro de tipos do perfil R2 foi 0,826. Com os limites de trecho da anotação, o mesmo classificador contextual obteve 0,963. As 25 respostas sem limite correspondente foram separadas pelo sistema em resposta e relato espontâneo. O classificador binário de continuidade subiu a 0,837 no R2 com saídas do estudante idênticas. A classificação de todos os trechos do paciente pelo modelo base obteve 0,762 e foi descartada. [Resultados e hashes](../evidencias/classificacao_piloto/otimizacao_conceitos_r2.json)

### Generalização na terceira amostra em português

Na terceira partição, 24 diálogos distintos somaram 156 perguntas e 149 atos clínicos anotados. A partição ficou fora do ajuste de pesos e das regras. A checagem não encontrou perguntas normalizadas de quatro palavras ou mais em comum com o treino ou com a validação anterior. O vocabulário de inferência, as regras e os critérios foram registrados por hash antes da execução.

| Perfil | F1 exato de conceitos | F1 exato de atributos | Perguntas exatas | F1 macro de tipos |
|---|---:|---:|---:|---:|
| Passo 700 | 0,120 | 0,017 | 26/156 | 0,642 |
| Passo 1.250 com associação R2 | 0,233 | 0,159 | 41/156 | 0,654 |
| Vocabulário ampliado, coordenação e foco | 0,233 | 0,159 | 41/156 | 0,654 |

O ganho de atributos sobre o passo 700 foi de 14,24 pontos percentuais, com IC 95% pareado de +6,72 a +22,87 pontos. As ablações de vocabulário, coordenação e foco alteraram três extrações e mantiveram as métricas na nova amostra. O candidato marcou 0,773 de F1 quando os rótulos de atributo são avaliados sem o conceito nos trechos encaminhados com limite correto. Sete dos 149 atos esperados usam conceitos cobertos pelo v4. Os pisos de cobertura, tipos, conceito e atributo ficaram pendentes. A promoção exige ainda a confirmação com referência independente. [Resultados e hashes do R3](../evidencias/classificacao_piloto/generalizacao_conceitos_r3.json)

Na análise exploratória do R3, um segundo passe do modelo local normalizou apenas os nomes dos conceitos. O F1 de conceito subiu de 0,233 para 0,297, e o F1 de atributos, de 0,159 para 0,234. Esse passe usa a mesma partição em que o problema foi identificado. Na análise de tipos, a execução completa obteve 0,654. Com os limites de trecho da anotação, o mesmo modo de classificação obteve 0,971. O agrupamento de respostas por confiança chegou a 0,783 na execução completa e manteve o encaminhamento do estudante, ainda abaixo do piso de 0,90. A comparação condicional de limites orienta a coleta de exemplos de resposta contínua e de mudança de assunto. [Diagnósticos e hashes](../evidencias/classificacao_piloto/generalizacao_conceitos_r3.json)

### Segmentação aprendida e extração em contexto

A rodada reutilizou as perguntas e anotações de desenvolvimento do R1, R2 e R3 para supervisionar o extrator. Essas três referências passam a integrar o treino desta variante. A nova receita mantém 600 exemplos, com 445 perguntas nativas das rodadas anteriores e 155 exemplos de revisão do treino anterior. A base inclui 69 perguntas com lista vazia e 62 exemplos com mais de um ato. A partição usada para medir a perda continua separada.

O segmentador aprende quais limites entre orações do paciente devem ser unidos, com base na pergunta anterior do estudante e nos trechos dos dois lados. O histórico de trechos primitivos que alimenta o estudante permanece idêntico. No R4, com 24 diálogos e 146 perguntas, o F1 macro de tipos subiu de 0,617 para 0,847 e a cobertura de 62,8% para 86,9%. Os 19 casos críticos passaram.

O diagnóstico do R4 acrescentou uma proteção para mudanças de assunto explícitas e recuperou relatos clínicos de abertura que haviam ficado sem tipo. Com esse ajuste, o R4 obteve F1 macro de 0,907 e cobertura de 91,5%. No R5, a nova amostra de 24 diálogos e 156 perguntas, o F1 macro subiu de 0,595 para 0,879 e a cobertura de 61,6% para 91,9%. As entradas e saídas do estudante coincidiram nos perfis e os 19 casos críticos passaram. [Evidência e hashes](../evidencias/classificacao_piloto/otimizacao_contexto_r4_r5.json)

O ajuste do extrator completou 300 passos a partir do checkpoint 1.250. A comparação em lotes fixou o classificador com limiar 0,28 e a pontuação v4. Nos 600 exemplos de treino, 19 tinham mais de um conceito com atributos distintos no mesmo trecho.

| Validação | F1 exato de conceito, passo 700 → candidato | F1 exato de atributos, passo 700 → candidato | Diferença de atributos e IC 95% |
|---|---:|---:|---:|
| R4 | 0,116 → 0,308 | 0,066 → 0,230 | +16,40 p.p. [+9,56 a +24,30] |
| R5 | 0,100 → 0,457 | 0,039 → 0,387 | +34,77 p.p. [+22,75 a +46,74] |

No R5, o processamento por oração elevou o F1 exato geral de atributos de 0,366 para 0,387 com os mesmos pesos. Entre 14 perguntas com atributos distintos por conceito, o F1 exato passou de 0,321 para 0,421, com três perguntas inteiramente corretas. A expansão experimental dos gatilhos linguísticos preservou o F1 de atributos e reduziu levemente o F1 de conceito. Os gatilhos da versão registrada foram conservados.

O reajuste do segmentador com dados do R4, escolhido pela transferência entre rodadas e autores, subiu o F1 macro do R5 para 0,893, com 93,2% de cobertura. O diagnóstico dos pedidos do estudante passou a conservar preâmbulos condicionais na pergunta e a reconhecer pedidos de identificação, como “Aponte onde sente a dor”. Na análise de tipos do R5, essas duas correções elevaram o F1 macro para 0,923 e a cobertura para 93,5%. O encaminhamento acertou 156 de 156 perguntas e o protocolo crítico passou em 19 de 19 casos. Essa análise foi conduzida após a abertura do R5. [Evidência e hashes](../evidencias/classificacao_piloto/otimizacao_contexto_r4_r5.json)

A verificação do perfil de escopo regenerou os dois diálogos do R5 com entradas do estudante alteradas e reaproveitou as extrações dos demais. A execução combinada obteve F1 macro de tipos de 0,926, cobertura de 93,5%, F1 exato de conceito de 0,454 e de atributos de 0,384. A interface de linha de comando confirmou o preâmbulo condicional, o pedido indireto e a classificação da resposta subsequente. O teste adicional de normalização semântica obteve 0,424 de F1 de atributos e 0,437 de conceito na mesma amostra aberta. Os pisos de conceito e atributos seguem pendentes e o R5 integra a calibração do perfil de escopo. [Relatório agregado](../evidencias/classificacao_piloto/otimizacao_contexto_r4_r5.json)

### Refinamento por evidência explícita

No R6, 24 diálogos e 145 perguntas inéditas foram avaliados após o congelamento de perfis e pesos. O refinador separado partiu dos pesos R4 e foi treinado por 120 passos com perguntas das rodadas R1 a R5. O R5 chegou a F1 macro de tipos de 0,953, cobertura de 95,2%, F1 exato de conceito de 0,475 e F1 de vínculo de 0,417. O segundo passe aprendido reduziu os dois F1s de extração para 0,439 e 0,394. A composição de nomes por menção explícita, aplicada diretamente ao R5, manteve o F1 de conceito e elevou o F1 de vínculo para 0,424. Os 19 casos críticos do fluxo-base passaram e a validade estrita do JSON foi de 98,6%.

O diagnóstico no R6 aberto avaliou um checkpoint anterior com quatro falas de histórico. A variante chegou a F1 de conceito de 0,460 e F1 de vínculo de 0,409, abaixo do R5 com composição direta. A etapa seguinte passou a usar pistas explícitas e a aplicar uma nova tentativa apenas quando a saída CMAS não passa no parser estrito. Nas frases com dois atributos distintos, a composição só edita os conceitos quando cada oração tem um atributo compatível com exatamente um dos atos extraídos.

No R7, com outros 24 diálogos e 144 perguntas, o candidato atingiu F1 macro de tipos de 0,931, cobertura de 94,2%, encaminhamento correto em 144 de 144 perguntas e 100% de validade CMAS. Nesta amostra, a primeira geração já era válida em todas as perguntas. O F1 exato de conceito ficou em 0,448, e o de vínculo passou de 0,402 para 0,409 sobre o R5. Comparado ao passo 700, o ganho de vínculo foi de 30,27 pontos percentuais, com intervalo pareado de 21,21 a 38,82 pontos. O número de perguntas clínicas indevidas foi zero nos dois perfis. Os pisos absolutos de 0,70 e 0,60 continuam pendentes. [Resultados R6 e R7](../evidencias/classificacao_piloto/otimizacao_vinculo_r6_r7.json)

No R8, 24 novos diálogos e 146 perguntas foram usados após o congelamento da variante de escopo restrito. Em relação ao passo 700, o F1 de conceito passou de 0,157 para 0,401 e o F1 de vínculo passou de 0,102 para 0,378. O intervalo de 95% do ganho de vínculo foi de +17,30 a +38,75 pontos percentuais. Em relação ao R5 na mesma amostra, o F1 de conceito ficou em 0,401 e o ganho de vínculo foi de 0,79 ponto, com intervalo de 0 a 2,40 pontos. A segmentação teve F1 macro de 0,932 e cobertura de 94,6%. A validade CMAS foi de 99,3%.

O R8 congelado mostrou dois atos clínicos indevidos em pedidos de organização da sala. A regra posterior os filtrou no diagnóstico dos mesmos dados, conservando o tipo de pergunta e o encaminhamento. A mudança manteve os resultados de R6 e R7, e deixou o R8 com F1 de conceito de 0,404 e F1 de vínculo de 0,379. Em 51 dos 81 erros de conceito da execução congelada, a categoria e os conjuntos de atributos já coincidiam com a referência. A promoção continua pendente dos pisos de conceito e vínculo e da referência humana conciliada. [Resultados e diagnósticos](../evidencias/classificacao_piloto/otimizacao_vinculo_r6_r7.json)
