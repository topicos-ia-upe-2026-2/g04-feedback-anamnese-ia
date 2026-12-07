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

## Comparação do candidato de 3.000 exemplos

O avaliador por perfis compara o passo 1.000, o bilíngue original do passo 700 e o LoRA-04. Os três compartilham o classificador de trechos, o dicionário v4 e a padronização de conceitos. Cada sistema usa o contexto do seu perfil. A variante de duração reutiliza os pesos do passo 1.000 e corrige `when check` em uma pergunta elíptica de duração quando o trecho anterior da mesma fala nomeia um único sintoma e a extração retorna esse sintoma. A saída mantém o ato original em `atos_cmas_brutos`.

Execute a partir de `src/`. A etapa de validação usa os oito diálogos de desenvolvimento e gera o manifesto dos perfis comparados. Defina o perfil que vai ao teste com base nessa etapa.

```sh
candidate=configs/cmas_candidato_pt_3000_duracao_explicita.json
validation_report=artifacts/cmas-pt-3000/validacao_tres_perfis_v1.json

.venv/bin/python -m motor.pilot_profiles validate \
  --candidate-profile "$candidate" --report "$validation_report"
```

Depois das duas anotações independentes e cegas, confira a conciliação e registre a revisão do dicionário v4. O congelamento verifica os hashes das fichas, da conciliação, do dicionário e dos perfis, além da separação dos grupos de diálogo. Cada pessoa que anota para o teste trabalha com o pacote cego. A ficha assistida pela IA serve para revisar a interface e o procedimento de anotação.

```sh
review_dir=../data/revisao-classificacao-piloto

.venv/bin/python -m motor.pilot_profiles freeze \
  --candidate-profile "$candidate" --validation-report "$validation_report" \
  --packet examples/classificacao_piloto/pacote_cego.json \
  --first "$review_dir/revisao-a.json" --second "$review_dir/revisao-b.json" \
  --reconciled "$review_dir/conciliacao.json" \
  --alias-review "$review_dir/revisao-equivalencias-v4.json" \
  --output data/teste-congelado-perfis

.venv/bin/python -m motor.pilot_profiles evaluate \
  --candidate-profile "$candidate" --validation-report "$validation_report" \
  --frozen data/teste-congelado-perfis
```

O relatório apresenta as métricas com limites exatos de trecho, os resultados por recorte, a latência por diálogo e os critérios de aceite do piloto. Os pisos de conceito e atributo usam o F1 exato. A pontuação com equivalências vem em campos separados. Os intervalos de 95% para a diferença de F1 exato com cada controle usam 2.000 reamostragens pareadas de diálogos inteiros. A avaliação cega gera `results.json` uma vez por referência congelada.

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

## Rodada de otimização dos atributos

A validação de desenvolvimento reúne 24 diálogos fictícios escritos em português brasileiro e 144 perguntas. Há 24 ocorrências por atributo em momento, início, duração, frequência e localização, além de 24 perguntas de organização. Os 150 exemplos fictícios de treino pertencem a outros grupos de diálogo. Os arquivos de desenvolvimento ficam separados dos 24 diálogos reservados ao teste cego. [Validação nativa](../src/examples/classificacao_piloto/valid_atributos_r1.jsonl) · [Suplemento de treino](../src/examples/classificacao_piloto/treino_atributos_r1.jsonl)

Execute a partir de `src/`. A opção de lote usa as mesmas entradas para os perfis com pesos compartilhados e registra o tempo conjunto. O diagnóstico separa os falsos negativos de encaminhamento da qualidade da extração nos trechos anotados que chegaram ao extrator. A avaliação cega usa inferência sequencial.

```sh
valid=examples/classificacao_piloto/valid_atributos_r1.jsonl
candidate=configs/cmas_candidato_pt_3000_duracao_explicita.json
recipe=configs/lora_atributos_r1.yaml
artifacts=artifacts/cmas-otimizacao-r1
dataset=data/cmas-otimizacao-r1

.venv/bin/python -m motor.pilot_profiles validate \
  --candidate-profile "$candidate" \
  --ablation-profile artifacts/cmas-pt-3000/perfil_selecionado.json \
  --validation "$valid" --batch-size 8 --report "$artifacts/validacao_nativa_controles.json"

# Execute o treino quando a comparação de desenvolvimento ficar abaixo da meta.
.venv/bin/python -m motor.cmas_targeted_data \
  --source data/cmas-pt-3000 --supplement examples/classificacao_piloto/treino_atributos_r1.jsonl \
  --validation "$valid" --packet examples/classificacao_piloto/pacote_cego.json \
  --recipe "$recipe" --output "$dataset"

.venv/bin/python -m motor.experiment_pt train \
  --data "$dataset" --artifacts "$artifacts" --variant balanced_pt --recipe "$recipe"

.venv/bin/python -m motor.cmas_targeted_selection \
  --run "$artifacts/balanced_pt" --data "$dataset" --recipe "$recipe" \
  --validation "$valid" --candidate-profile "$candidate" \
  --report "$artifacts/selecao_checkpoint.json" --output-profile "$artifacts/perfil_selecionado_treino.json"
```

Se a seleção produzir um novo perfil, valide-o com `motor.pilot_profiles validate` e a mesma opção `--validation`. Use o relatório dessa execução no congelamento. A promoção exige ganho de pelo menos 0,05 de F1 micro exato de atributos sobre o passo 700, limite inferior do IC 95% acima de zero, perda de conceito de até 0,01, cumprimento dos pisos do piloto e estabilidade dos falsos positivos de encaminhamento e das saídas clínicas sem ato esperado. O campo `promotion.eligible` só indica promoção em uma execução cega. O valor falso mantém o passo 700 como padrão.

## Associação de sintomas e atributos

O perfil experimental `configs/cmas_candidato_conceitos_r2.json` usa o checkpoint 1.250 e um vocabulário para localizar menções a sintomas. A associação por menção atua quando o extrator retorna um sintoma com um atributo. Uma menção explícita prevalece sobre o contexto. Para uma referência elíptica, a regra exige evidência no trecho anterior da mesma fala ou nas duas falas anteriores. Quando há dois referentes plausíveis ou uma citação, a saída do extrator é preservada. O perfil também permite consolidar trechos consecutivos de relato espontâneo do paciente. Os trechos e o encaminhamento do estudante seguem o classificador com limiar 0,28.

O vocabulário de inferência fica em `configs/cmas_terminologia_extracao_r2.json`. O hash consta do perfil e da seleção. O dicionário v4 continua sendo o mesmo em todos os sistemas e o F1 exato verifica o conjunto de pares conceito e atributo da anotação. O JSON da anamnese mantém o ato original em `atos_cmas_brutos` quando a associação modifica o resultado.

Execute de `src/`:

```sh
.venv/bin/python -m motor.pilot_profiles validate \
  --candidate-profile configs/cmas_candidato_conceitos_r2.json \
  --validation examples/classificacao_piloto/valid_conceitos_r2.jsonl \
  --batch-size 3 --report artifacts/cmas-otimizacao-r2/validacao_nativa_r2.json
```

Os 24 diálogos e 145 perguntas dessa validação são sintéticos e pertencem ao desenvolvimento. Para a confirmação, use o pacote novo em `data/revisao-classificacao-piloto/confirmacao-r2/` na raiz do repositório. Cada revisor recebe seu próprio ZIP com transcrição, guia e formulário HTML em branco. O pacote contém 24 transcrições sintéticas e 348 falas. A contagem definitiva de perguntas vem das fichas humanas.

## Segmentação aprendida e associação por oração

O perfil experimental R5 usa o checkpoint de 300 passos, a partir do passo 1.250. Ele passa ao extrator a fala anterior e o trecho imediatamente anterior da mesma fala quando existe. Em perguntas com dois pedidos explícitos coordenados, extrai cada oração com o atributo solicitado e verifica a concordância antes de unir os atos. O tipo de fala do estudante usa o limiar 0,28. O segmentador do paciente conserva os limites originais usados no histórico do estudante.

Execute a partir de `src/`. O primeiro comando pressupõe um diretório de saída novo.

```sh
.venv/bin/python -m motor.cmas_contextual_training \
  --source examples/classificacao_piloto/valid_atributos_r1.jsonl \
           examples/classificacao_piloto/valid_conceitos_r2.jsonl \
           examples/classificacao_piloto/valid_conceitos_r3.jsonl \
  --aliases configs/cmas_equivalencias_v4.json \
  --rehearsal data/cmas-otimizacao-r1/balanced_pt/train_rows.jsonl \
  --loss data/cmas-otimizacao-r1/valid_loss_rows.jsonl \
  --recipe configs/lora_contexto_r4.yaml --output data/cmas-otimizacao-r4

.venv/bin/python -m motor.experiment_pt train \
  --data data/cmas-otimizacao-r4 --artifacts artifacts/cmas-otimizacao-r4 \
  --variant balanced_pt --recipe configs/lora_contexto_r4.yaml

.venv/bin/python -m motor.pilot_profiles validate \
  --candidate-profile configs/cmas_candidato_contexto_r5.json \
  --validation examples/classificacao_piloto/valid_contexto_r5.jsonl \
  --batch-size 4 --report artifacts/cmas-otimizacao-r4/validacao_reproducao.json
```

O perfil de diagnóstico `configs/cmas_candidato_escopo_r5.json` incorpora o reajuste de limites, preserva preâmbulos condicionais e reconhece pedidos de identificação como “aponte onde”. Nessa configuração, o R5 integra a calibração. O validador confere os grupos usados no ajuste para evitar sua reutilização em uma avaliação de confirmação.

## Diagnóstico de conceito e vínculo

Relate três números para cada candidato. O F1 de conceito compara a categoria e o nome após aplicar o dicionário v4. O F1 de atributos isolados compara os rótulos de atributo nos trechos corretamente encaminhados. O F1 de vínculo exige a correspondência conjunta entre categoria, conceito e atributo. O último é o critério de ganho sobre o passo bilíngue 700. Para perguntas com múltiplos conceitos e atributos distintos, informe também quantas extrações inteiras acertaram a associação.

Cada rodada reserva os diálogos antes da inferência. O registro fixa a referência, os pesos, o dicionário, o limiar 0,28 e as fontes da avaliação. Preserve a separação por grupo, a checagem de perguntas repetidas e o intervalo pareado por diálogo. Dentro da avaliação sintética, um caso com pergunta correta e nome divergente continua contando como erro de conceito e vínculo. A confirmação do piloto usa as duas revisões humanas independentes, a conciliação e o registro das equivalências v4.

A retomada de avaliações congeladas reutiliza as predições registradas conforme a identidade da referência. No R8, o registro do candidato também inclui o SHA das predições primárias para vincular o resultado final à mesma execução.

## Ajuste do extrator a partir do R5

A rodada R9 treina o extrator principal na saída completa `slot`, `value` e `attributes`. A amostra tem 300 perguntas revisadas das rodadas R6–R8, 150 contrastes sintéticos e 150 exemplos do treino anterior. Dez grupos completos do R8 ficam reservados para seleção. O manifesto registra as fontes, os grupos reservados e os hashes. A auditoria local inclui o trecho, o contexto e as divergências para revisão do v4.

Execute de `src/`, com o modelo fixado em cache e o MLX com acesso ao Metal.

```sh
.venv/bin/python -m motor.cmas_link_training
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.experiment_pt train \
  --data data/cmas-otimizacao-r9 --artifacts artifacts/cmas-otimizacao-r9 \
  --variant balanced_pt --recipe configs/lora_vinculo_r9.yaml
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.cmas_link_evaluation select
```

A seleção compara os passos 150 e 300 às predições congeladas do R8 nas 61 perguntas reservadas. Cada checkpoint é medido com e sem `room_organization_guard`, que preserva o encaminhamento e retira atos clínicos de pedidos de organização reconhecidos. O segmentador, o limiar de 0,28 e as regras de escopo do R8 são compartilhados pelas quatro variantes. O candidato precisa melhorar conceito e vínculo e passar os controles de regressão. A ordem de seleção é F1 de vínculo, F1 de conceito e menor número de passos. Com empate entre as duas variantes do mesmo passo, a proteção tem preferência. A trajetória e a ablação ficam em `artifacts/cmas-otimizacao-r9/selecao.json`. Os quatro diálogos de regressão da proteção também são medidos em cada configuração, à parte da seleção.

Quando houver candidato elegível, registre os hashes das partições inéditas antes de ler as anotações. Use os mesmos arquivos, na mesma ordem, nas duas etapas.

```sh
r9=artifacts/cmas-otimizacao-r9
.venv/bin/python -m motor.cmas_link_evaluation freeze "$r9/referencia-a.jsonl" "$r9/referencia-b.jsonl"
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.cmas_link_evaluation validate \
  "$r9/referencia-a.jsonl" "$r9/referencia-b.jsonl"
```

A comparação inédita pontua os três sistemas com o v4 e calcula o intervalo de 95% por reamostragem pareada dos diálogos. O relatório inclui os F1s exatos, o acerto integral de perguntas com múltiplos conceitos e os atos clínicos em trechos sem ato de referência. A confirmação humana depende de os critérios da validação inédita passarem e do recebimento das duas fichas independentes, da conciliação e da revisão do dicionário v4. O congelamento confere o hash do pacote reservado e a avaliação consulta o registro de uso único da transcrição.

```sh
reviews=../data/revisao-classificacao-piloto/confirmacao-r2
.venv/bin/python -m motor.cmas_link_evaluation freeze-blind \
  --packet "$reviews/pacote_cego.json" --first "$reviews/revisao-a.json" \
  --second "$reviews/revisao-b.json" --reconciled "$reviews/conciliacao.json" \
  --alias-review "$reviews/revisao-equivalencias-v4.json" --output "$r9/teste-cego"
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.cmas_link_evaluation evaluate-blind "$r9/teste-cego"
```

### Resultado do R9

Nos dez diálogos reservados para seleção, o passo 300 elevou o F1 exato de conceito de 0,427 para 0,444 e o de vínculo de 0,411 para 0,450 em relação ao R8. O passo 150 ficou em 0,441 e 0,389. O passo 300 com proteção passou os controles de seleção e produziu a mesma saída individual e em lote nos cinco diálogos conferidos. Nas três perguntas de organização da regressão, a proteção retirou três atos indevidos no passo 150. O passo 300 produziu zero atos nos mesmos casos com a proteção ligada ou desligada.

Na validação sintética inédita de 24 diálogos e 149 perguntas, o R9 chegou a F1 de conceito de 0,471 e F1 de vínculo de 0,386. O vínculo ganhou 7,26 pontos percentuais sobre o R8 e 31,71 sobre o passo 700. O IC 95% pareado do ganho sobre o passo 700 foi de +23,27 a +40,22 pontos percentuais. O R9 acertou integralmente 8 das 28 perguntas com múltiplos conceitos, contra 3 do R8 e 0 do passo 700.

O candidato ficou abaixo das metas de conceito, vínculo, F1 macro de segmentação e precisão e recall de encaminhamento. Passou em cobertura, validade JSON e nos 19 casos críticos. A contagem estrita registrou 21 atos em trechos sem ato de referência, contra 22 do R8 e 18 do passo 700. Dos 21, 19 ocorreram em trechos que sobrepunham perguntas clínicas sem coincidir nos limites e dois ocorreram em perguntas administrativas. Os 16 falsos positivos estritos de encaminhamento também sobrepunham perguntas de referência com limites diferentes.

A otimização segue aberta. O próximo ajuste deve distinguir as falhas de limites das falhas do extrator por meio de uma comparação com limites de referência em desenvolvimento. Para o extrator, use os erros auditados para separar troca de referente, perda de qualificador e variantes de nomenclatura antes de rever os contrastes. A confirmação humana aguarda as duas revisões independentes, a conciliação e a revisão do dicionário v4. [Evidência agregada do R9](../evidencias/classificacao_piloto/ajuste_vinculo_r9.json)

A próxima rodada tem 24 novos diálogos sintéticos e 147 perguntas reservados em duas partições, com hashes registrados em `src/artifacts/cmas-otimizacao-r9/registro_proxima_amostra.json`.

## Ajuste de limites e vínculo no R10

A calibração usa os 12 diálogos ímpares da validação R9 já aberta. Os 12 diálogos pares, com 75 perguntas, formam a seleção de desenvolvimento. A análise com os limites de referência passa os trechos pelo classificador e pelo extrator, sem entregar os tipos e os atos anotados. Essa análise estima o efeito dos limites sob as condições do experimento.

O perfil R10 avalia separadamente as junções de perguntas, a recuperação do relato do paciente e a opção completa de segmentação. O LoRA parte dos pesos selecionados no R9 e processa 100 perguntas revisadas, 100 contrastes e 100 exemplos do treino anterior. Os contrastes cobrem qualificadores anatômicos e clínicos, conceitos concorrentes, foco da pergunta e organização da consulta. O limiar do encaminhamento continua em 0,28 e a pontuação usa o dicionário v4.

Execute de `src/` com o modelo fixado em cache e acesso ao Metal.

```sh
.venv/bin/python -m motor.cmas_link_training_r10
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.experiment_pt train \
  --data data/cmas-otimizacao-r10 --artifacts artifacts/cmas-otimizacao-r10 \
  --variant balanced_pt --recipe configs/lora_vinculo_r10.yaml
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.cmas_evaluation_r10 select
```

A seleção avalia os passos 75 e 150 e verifica regressões sobre o R9 no mesmo conjunto. Cada LoRA precisa melhorar conceito e vínculo também em relação aos pesos do R9 sob a mesma política de limites. Se houver uma configuração elegível, congele o perfil e os hashes da amostra reservada, com 24 novos diálogos e 147 perguntas.

```sh
.venv/bin/python -m motor.cmas_evaluation_r10 freeze
HF_HUB_OFFLINE=1 .venv/bin/python -m motor.cmas_evaluation_r10 validate
```

A validação inédita compara R10, R9 e passo 700, aplicando os mesmos critérios de promoção e bootstrap pareado por diálogo.
