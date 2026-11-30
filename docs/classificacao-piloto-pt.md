# Classificação de anamneses em português brasileiro

A aplicação aceita diálogos com os falantes marcados e classifica cada trecho em quatro tipos. O CMAS recebe somente os trechos encaminhados como perguntas do estudante. O roteiro do caso usa esses atos para vincular cada item às evidências de origem.

## Base de classificação em português

O perfil de referência para desenvolvimento é `configs/cmas_candidato_nomes_v4.json`. Ele fixa a revisão do Qwen3-4B, o adaptador bilíngue de 700 passos, o classificador por trecho com limiar 0,28, o contexto `presenca_temporal` e o dicionário v4. O contexto reúne a recuperação de referentes, a reformulação de duração, a segunda tentativa guiada por conceito e as revisões de atributos. A saída padroniza os conceitos por categoria e registra os atos originais em `atos_cmas_brutos` quando há alteração. [Perfil da base](../src/configs/cmas_candidato_nomes_v4.json)

Execute a partir de `src/` com as dependências de `requirements-ml.txt` e o checkpoint bilíngue local. O motor carrega o perfil por padrão e confere os hashes dos artefatos.

```sh
.venv/bin/python -m motor.anamnese examples/classificacao_piloto/anamnese.txt \
  --roteiro examples/roteiro_respiratorio.json
```

Use `Estudante:`, `Paciente:`, `Entrevistador(a):` ou `Médico(a):`. As formas masculina e feminina também são reconhecidas. Use indentação para continuar a fala em outra linha. `Falante indefinido:` e `Falante desconhecido:` solicitam revisão do papel. O parser aponta linha e coluna quando uma linha não segue o formato. A entrada JSON com `dialogue_id` e `turns` continua disponível pela mesma interface.

`texto_original` contém a transcrição recebida. Cada fala e trecho da entrada de texto inclui `origem` com intervalo no documento. Os índices `inicio` e `fim` em cada trecho também permitem fatiar o texto da própria fala. Todos os intervalos contam caracteres Unicode, com início incluso e fim exclusivo. O motor usa uma cópia NFC com espaços uniformizados e mantém pontuação, citações, marcadores e números. A remoção de hesitações fica desabilitada.

`status_analise` sinaliza quando alguma parte requer revisão. `status_tipo`, `status_cmas` e `motivos` detalham a situação por trecho. `encaminhado_cmas` registra a tentativa de extração, inclusive quando a saída é inválida. A extração válida e vazia tem `atos_cmas: []`. A aplicação preserva os atos válidos em outros trechos e os seus intervalos em `evidencias_trechos`. Os itens que dependem de evidência indisponível ficam inconclusivos.

### Comparar melhorias com a base

Use a base como controle nos próximos experimentos. Registre cada variante em um perfil próprio e informe esse arquivo com `--cmas-profile`. Compare as saídas nos mesmos oito diálogos de validação, registrando F1 macro de tipos, cobertura, encaminhamento, validade do CMAS e F1 de conceito e atributo com as duas formas de pontuação.

| Indicador da base | Resultado na validação |
|---|---:|
| F1 macro de tipos por trecho | 0,910 |
| Cobertura por trecho | 96,4% |
| Perguntas encaminhadas e saídas válidas | 32/32 |
| Encaminhamentos indevidos | 0 |
| F1 exato de conceito e de atributo | 1,000 / 1,000 |
| F1 de conceito e de atributo com equivalências | 1,000 / 1,000 |

Esses resultados são a referência de desenvolvimento. O teste final fica para depois das duas revisões humanas e da conciliação. [Reprodução da base](../evidencias/classificacao_piloto/validacao_base_classificacao_pt_v1.json) · [Comparação com o LoRA-04](../evidencias/classificacao_piloto/validacao_cmas_nomes_v4_vs_lora04.json)

## Modos avaliados durante o desenvolvimento

Os parâmetros manuais usam `--type-model` e `--adapter`. Para reproduzir o ensaio de recuperação revisada de referentes e equivalências no roteiro, acrescente `--cmas-context mesma_fala_v2 --cmas-aliases configs/cmas_equivalencias_v2.json`. A saída `atos_cmas` conserva os valores emitidos pelo modelo nesse modo. [Comparação das duas mudanças](experimentos.md#equivalências-e-contexto-da-mesma-fala-no-bilíngue)

O modo `--cmas-context mesma_fala_duracao` experimenta reformular perguntas elípticas de duração com um referente explícito e reconhecido no dicionário. Esse modo usa `configs/cmas_equivalencias_v3.json` por padrão. A reformulação atua na entrada do extrator e mantém o texto original, as posições dos trechos e os atos emitidos pelo modelo na saída. [Ablação da duração](experimentos.md#duração-da-coceira-no-checkpoint-bilíngue)

O modo experimental `--cmas-context conceito_explicito` usa `configs/cmas_equivalencias_v4.json`. Quando encontra um único conceito na pergunta ou no referente já recuperado, pode refazer uma extração divergente com esse conceito explícito. A evidência mantém o trecho e os intervalos da transcrição original. [Comparação das trocas de conceito](experimentos.md#trocas-de-conceito-com-pistas-extraídas-da-pergunta)

O modo experimental `--cmas-context atributos_explicitos` acrescenta uma revisão do atributo para perguntas de sintoma com um foco explícito. Quando há uma revisão, o trecho inclui o ato original em `atos_cmas_brutos` e o ato revisado em `atos_cmas`. [Comparação dos seis desacordos](experimentos.md#atributos-explícitos-no-checkpoint-bilíngue)

O modo experimental `--cmas-context presenca_temporal` inclui a revisão de atributos explícitos e trata a checagem de presença de inchaço com “depois” sem complemento. [Ablação da presença temporal](experimentos.md#presença-de-inchaço-com-referência-temporal)

## Reproduzir a primeira configuração candidata do CMAS

O perfil fixa o checkpoint bilíngue de 700 passos, o classificador de tipos ampliado, o dicionário v4 e o contexto `presenca_temporal`. Esse contexto reúne a recuperação do referente, a reformulação de duração, a segunda tentativa guiada por conceito e a revisão de atributos. O motor verifica os hashes antes de carregar os arquivos locais. [Perfil candidato](../src/configs/cmas_candidato_v1.json)

```sh
.venv/bin/python -m motor.anamnese examples/classificacao_piloto/anamnese.txt \
  --roteiro examples/roteiro_respiratorio.json \
  --cmas-profile configs/cmas_candidato_v1.json
```

Compare o perfil com o LoRA-04 nos oito diálogos de validação usando o mesmo classificador de tipos e o mesmo dicionário para a métrica com equivalências.

```sh
.venv/bin/python -m motor.cmas_profile --report artifacts/validacao_cmas_candidato_v1.json
```

## Padronizar nomes na saída do CMAS

O perfil `configs/cmas_candidato_nomes_v4.json` usa o adaptador de 700 passos e o limiar 0,28. O campo `canonicalize_values` aplica os nomes canônicos do dicionário v4 depois da extração e das correções, segundo a categoria CMAS. O campo `atos_cmas_brutos` conserva o ato anterior à padronização ou à correção já registrada.

```sh
.venv/bin/python -m motor.anamnese examples/classificacao_piloto/anamnese.txt \
  --roteiro examples/roteiro_respiratorio.json \
  --cmas-profile configs/cmas_candidato_nomes_v4.json

.venv/bin/python -m motor.cmas_name_ablation \
  --report artifacts/validacao_cmas_nomes_v4.json
```

O relatório compara as duas saídas a partir da mesma inferência de validação. O F1 exato usa os nomes emitidos em cada condição e as anotações originais. A comparação verifica igualdade dos atos com equivalências em cada trecho encaminhado.

## Reforço de duração e limiar de 0,28

O perfil `configs/cmas_candidato_limiar_028.json` usa o checkpoint de 700 passos e muda somente o limiar do classificador por trecho. O experimento de duração usa esse mesmo classificador e faz sete substituições no conjunto bilíngue de treino. Os exemplos adicionados são perguntas sobre duração de sintomas de sete diálogos distintos do MediTOD, com alvo e contexto em português. Os arquivos do corpus ficam em `src/data/classificacao-duracao-v1/`.

O treino repete a configuração do LoRA bilíngue com 1.000 passos, incluindo a primeira passagem pelos sete exemplos substitutos. O cronograma da taxa de aprendizado é o da rodada de 800 passos. A ordem reconstruída para o MLX-LM 0.32.2 localiza a última das sete trocas no passo 810.

```sh
.venv/bin/python -m motor.experiment_pt train \
  --data data/classificacao-duracao-v1 \
  --artifacts artifacts/classificacao-duracao-v1 \
  --variant balanced_pt --recipe configs/lora_trechos_duracao_pt.yaml

.venv/bin/python -m motor.cmas_duration_training \
  --report artifacts/validacao_cmas_duracao_v1.json \
  --new-profile artifacts/cmas_candidato_duracao_v1.json
```

A comparação usa os oito diálogos de validação do piloto. Reavalia o candidato atual, mede o limiar isoladamente e compara os checkpoints do novo treino mantendo o dicionário v4 e o contexto final. A seleção do novo checkpoint usa a validade e os F1 exatos de atributo e conceito. A recomendação de troca dos pesos exige ganho sem queda na validade, no encaminhamento ou nas quatro medidas de F1.

## Reproduzir o treino e a comparação

O perfil `configs/classificacao_pt_v1.json` fixa as metas e o contexto principal. O classificador usa os dois trechos válidos anteriores. O CMAS recebe o trecho alvo e até duas falas anteriores. A alternativa usa o trecho imediatamente anterior da própria fala quando a pergunta contém uma pista elíptica e o trecho anterior nomeia o assunto. A calibração só promove essa alternativa se recuperar mais conceitos ou atributos no recorte anotado, sem aumentar falsos positivos ou saídas inválidas e sem perder acertos no conjunto.

O classificador por trecho de referência já está em `configs/tipo_trechos_pt_referencia.json`. Os comandos abaixo regeneram o candidato e medem roteamento, cobertura, tipos e a suíte crítica em CPU.

```sh
.venv/bin/python -m motor.pilot_pt fit-type \
  --train examples/anamneses_trechos_pt/train.jsonl \
  --train examples/classificacao_piloto/train_extra.jsonl \
  --type-model artifacts/tipo_trechos_pt_reproduzido.json \
  --report artifacts/ajuste_tipo_piloto.json

.venv/bin/python -m motor.pilot_pt validate --type-only \
  --report artifacts/validacao_tipos_piloto.json
```

O treino LoRA pareado usa 1.000 exemplos, lote 1 e 800 passos por rodada, com a receita do LoRA-04. Os dois ajustes usam os mesmos IDs, respostas e ordem de amostragem. A variante bilíngue traduz 500 alvos e os respectivos contextos. A preparação conserva apenas falas que correspondem a um único trecho e usa o tokenizer para aplicar o limite de 512 tokens. O manifesto agrega os exemplos com múltiplos atos, os rótulos raros, os alvos vazios e as exclusões.

```sh
.venv/bin/python -m motor.prepare_paired plan \
  --output data/classificacao-piloto-v2

.venv/bin/python -m motor.experiment_pt train \
  --data data/classificacao-piloto-v2/ingles \
  --artifacts artifacts/classificacao-piloto-v2 \
  --variant balanced_en --recipe configs/lora_trechos_pt.yaml

.venv/bin/python -m motor.prepare_paired translate \
  --output data/classificacao-piloto-v2
```

Use `--reuse` no planejamento para reaproveitar as traduções de um cache anterior com os mesmos IDs e hashes. O comando de tradução pode ser retomado. Confira a fila `translation_review.jsonl` com a fala original, a tradução, os atos e o motivo da revisão. Verifique se a tradução preserva a categoria, o conceito e o atributo perguntado, além da negação, dos números, das unidades e da referência ao contexto. Para confirmar ou corrigir uma linha, inclua `dialogue_id`, `uid`, `source_sha256`, `translation` e `revisada: true` em `revisadas.jsonl`. Se uma tradução ultrapassar o limite do tokenizer, o build grava os IDs em `translation_over_length.json` para conferência.

```sh
.venv/bin/python -m motor.prepare_paired build \
  --output data/classificacao-piloto-v2 \
  --reviewed data/classificacao-piloto-v2/revisadas.jsonl

.venv/bin/python -m motor.experiment_pt train \
  --data data/classificacao-piloto-v2/bilingue \
  --artifacts artifacts/classificacao-piloto-v2 \
  --variant balanced_pt --recipe configs/lora_trechos_pt.yaml

.venv/bin/python -m motor.pilot_pt validate \
  --paired-data data/classificacao-piloto-v2 \
  --trained-runs artifacts/classificacao-piloto-v2 \
  --report artifacts/validacao_completa_piloto.json
```

O relatório compara o sistema atual, o classificador ampliado com LoRA-04 e os dois ajustes novos. A seleção percorre os checkpoints de cada ajuste na mesma validação, com prioridade à validade mínima, seguida por F1 de atributo e F1 de conceito. A inferência usa temperatura 0, 192 tokens e parser estrito. A validação agrupa entradas idênticas em lotes e registra o tempo de geração compartilhado. O teste mede a latência por diálogo com a execução sequencial do motor. Os pesos LoRA, dados MediTOD e traduções ficam no armazenamento local.

## Preparar a referência humana do teste final

O pacote cego inclui 24 diálogos fictícios e as indicações de falante da transcrição. As duas pessoas anotam falantes, tipos, limites, conceitos e atributos de forma independente. As instruções de coordenação descrevem como distribuir as fichas, conciliar as divergências e conferir o dicionário v4. [Pacote cego](../src/examples/classificacao_piloto/pacote_cego.json) · [Guia de revisão](../src/examples/classificacao_piloto/README.md) · [Coordenação e conciliação](revisao-piloto-conciliacao.md)

## Comandos do protocolo de ajustes pareados

Os comandos desta seção pertencem ao protocolo anterior, com a seleção de quatro sistemas no relatório `validacao_completa_piloto.json`. O congelamento e a avaliação do perfil candidato consolidado e do LoRA-04 ficam para depois da conciliação.

```sh
.venv/bin/python -m motor.pilot_pt compare-reviews \
  --packet examples/classificacao_piloto/pacote_cego.json \
  --first data/revisao-1.json --second data/revisao-2.json \
  --output data/divergencias-piloto.json

.venv/bin/python -m motor.pilot_pt freeze \
  --packet examples/classificacao_piloto/pacote_cego.json \
  --first data/revisao-1.json --second data/revisao-2.json \
  --reconciled data/conciliacao-piloto.json \
  --alias-review ../evidencias/classificacao_piloto/revisao_equivalencias.json \
  --validation-report artifacts/validacao_completa_piloto.json \
  --output data/teste-congelado-piloto

.venv/bin/python -m motor.pilot_pt evaluate \
  --frozen data/teste-congelado-piloto \
  --validation-report artifacts/validacao_completa_piloto.json \
  --trained-runs artifacts/classificacao-piloto-v2
```

O avaliador registra um resultado por referência congelada e verifica os hashes da configuração, das anotações e dos pesos. A cobertura de classificação é a proporção dos trechos anotáveis com tipo atribuído nos limites exatos. A precisão e o recall de encaminhamento usam os mesmos limites e incluem tentativas com saída inválida. Os F1 de conceito e atributo são micro, no sistema completo. Perguntas perdidas contam como falsos negativos. As equivalências são aplicadas por categoria e aparecem em métricas separadas. O acerto exato verifica o conjunto de atos de cada pergunta humana, inclusive listas vazias. Os relatórios incluem recortes de fala mista, pergunta indireta, referência contextual e ruído, tempo por diálogo e erros com intervalos. O resultado só indica `piloto` se todas as metas forem atingidas. Os demais candidatos ficam em `revisao_assistida`.
