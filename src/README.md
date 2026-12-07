# Executar o motor de feedback de anamnese

O protótipo da E3 recebe transcrição revisada em português e devolve feedback estruturado por roteiro. O experimento da E2 mede a extração retrospectiva de atos `inquire` das falas do entrevistador no MediTOD em inglês. [Relatório da E3](../docs/E3-aplicacao.md) · [Validação em português](../docs/classificacao-piloto-pt.md)

## Ambiente e execução

Requer macOS em Apple Silicon para MLX/Metal. O ambiente medido usa Python 3.12;
o núcleo sem MLX mantém sintaxe compatível com Python 3.9. Os pesos ocupam cerca
de 2,3 GB no cache Hugging Face. A lista exata de dependências está em
`requirements-ml.txt`.

Partindo desta pasta (`src/`):

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ml.txt
export PYTHONPATH="$PWD"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
.venv/bin/python -m pytest tests -q
.venv/bin/ruff check --target-version py39 motor tests configs
.venv/bin/python -m motor.data
.venv/bin/python -m motor.evaluate --variant b0
.venv/bin/python -m motor.evaluate --variant b1
.venv/bin/python -m motor.train
.venv/bin/python -m motor.evaluate --variant lora
.venv/bin/python configs/registrar_proveniencia.py
```

Os comandos acima reproduzem a primeira adaptação (LoRA-02). As rodadas de correção usam pastas próprias
(`data/<run>/`, `artifacts/<run>/`, `../evidencias/<run>/`), sem sobrescrever as anteriores:

```sh
.venv/bin/python -m motor.train --config configs/lora04.yaml --run lora04
.venv/bin/python -m motor.select --run lora04        # F1 de extração por checkpoint na validação
.venv/bin/python -m motor.evaluate --variant lora --adapter artifacts/lora04/melhor --evidence ../evidencias/lora04 --tag holdout
.venv/bin/python -m motor.evaluate --variant lora --adapter artifacts/lora04/melhor \
  --rows data/prepared/test_rows.jsonl --evidence ../evidencias/teste_completo --tag lora04
```

O teste de integração do template usa o tokenizer local quando ele está no cache. Os testes HTTP usam as dependências da API e `httpx2==2.16.0`. Para rodar essas checagens sem carregar as matrizes do modelo, instale dependências conforme a [configuração da CI](../.github/workflows/ci.yml).

Os comandos de dados e modelo baixam as revisões fixadas no código. Arquivos
brutos existentes são conferidos contra SHA-256 conhecido. As variáveis acima
forçam download por HTTP, porque o download via Xet travou na execução registrada.
Não é necessário token ou serviço de inferência remoto. Downloads públicos
transferem os arquivos de origem; a inferência e o treino ocorrem localmente.

**Reexecutar substitui os artefatos e relatórios de mesmo nome.** Faça uma cópia
de `src/artifacts/` e `evidencias/` antes de repetir caso queira preservar esta execução.

## Partições, piloto e evidências

O corpus completo é preparado. A divisão é por grupos de diálogos com conteúdo
idêntico: SHA-256 da sequência ordenada de `(speaker, text)`. IDs diferentes de
uma entrevista duplicada ficam na mesma partição. O manifesto e as listas de
IDs ficam em `../evidencias/`; dados textuais ficam em `data/` e não são versionados.

O piloto filtra exemplos cujo template completo, incluindo a resposta, tem no
máximo 512 tokens. Isso evita cortar o alvo durante treinamento. São sorteadas
256 amostras elegíveis de treino e 16 de validação na primeira preparação; seus
IDs são fixados em `configs/piloto_ids.json` e preservados na execução corrigida.
**40 atualizações de lote1
não equivalem a treinar em todas as 256 amostras**. Quatro camadas finais recebem
LoRA de rank8 e scale16, com taxa1e-4 e prompt mascarado na perda. A configuração
está em `configs/lora_piloto.yaml`; não houve busca de hiperparâmetros.

O holdout é escolhido antes de B1/LoRA e permanece fixo para B0/B1/LoRA: 24 falas
em inglês, estratificadas em 4 sem ato, 8 com atributo e 12 outras positivas.
Essa amostra diagnóstica pequena não estima o desempenho populacional. A
seleção e os hashes podem ser auditados em `manifesto_dados.json` e
`manifesto_piloto.json`.

B0 usa um léxico obtido de **todos** os rótulos de treino, enquanto LoRA usa o
subconjunto piloto. O orçamento de exemplos não é equalizado. B1 e LoRA usam o
mesmo prompt, histórico de duas falas, temperatura0, limite192 tokens e parser.
Nenhum reparo de JSON, remoção de markdown ou repetição para melhorar a validade
é realizado. Falhas ficam explícitas; não são interpretadas como ausência de
investigação.

As métricas usam conjuntos exatos por fala: ato=`(slot, value, atributos)`,
slot/valor=`(slot, value)` e atributo=`(slot, value, atributo)`. Normalizam-se
caixa e espaços; sinônimos e valores compostos permanecem distintos. O F1 macro
usa os mesmos slots presentes no gold para todos os sistemas. Saída inválida
conta todos os atos gold como falsos negativos. Apresente F1 sempre junto com
validade de JSON e acerto exato por turno, pois F1 isolado não penaliza uma
saída inválida num turno cujo gold é vazio.

`../evidencias/treinamento.log` e `execucao_treino.json` registram perdas, tempo,
configuração, versões, memória RSS amostrada, pico MLX informado pelo treinador
e hashes. `metricas_{b0,b1,lora}.json` contém métricas agregadas e IDs; saídas
textuais por amostra ficam apenas em `artifacts/predictions_*.jsonl`, ignorado
pelo Git. RSS e alocação MLX são medidas diferentes, e não devem ser somadas.
Na tentativa original arquivada, B1 foi iniciado enquanto o modelo ainda baixava:
seus campos `load_seconds` e `total_seconds` incluem a espera pelo cache. A rodada
corrigida usa o modelo já no cache. As latências por
fala em `latency_seconds` excluem carregamento e download e são a medida de
inferência comparável. A validação no treino é realizada antes das atualizações
1, 20 e 40; os eventos registram corretamente 0, 19 e 39 atualizações concluídas.
Cada passagem de validação sorteia quatro das 16 amostras; sua perda não usa um
miniconjunto fixo. O holdout de geração permanece fixo nas três comparações.
`configs/registrar_proveniencia.py` acrescenta aos relatórios os hashes observados
após as execuções, valida a integridade de código, checkpoint e predições, e
registra o momento dessa observação. Não altera as predições originais.

## Correção do template e limite do experimento

A primeira tentativa treinou com o template do conversor MLX, que inseria
automaticamente `<think>...</think>` antes das respostas supervisionadas. As
24 saídas LoRA falharam no parser JSON estrito. O experimento completo foi
preservado em `../evidencias/experimento_01_template_original/`; textos, dados e
pesos dessa tentativa ficam em `artifacts/experimento_01_template_original/`.

Foi aplicada a versão oficial do template de `Qwen/Qwen3-4B-Instruct-2507`,
revisão `cdbee75f17c01a7cc42f958dc650907174af0554`, nas etapas de preparação,
treinamento e inferência. Ela é verificada por SHA-256 antes de uso. O teste real
confere que a continuação supervisionada contém somente JSON e EOS; a auditoria
verificou todos os 272 alvos piloto e os 24 prefixos de inferência. Nenhum
prefixo de inferência mudou; os marcadores indevidos deixaram de ser ensinados.
O parser continua estrito e não remove marcadores ou conserta respostas.
A licença Apache-2.0 desse template de terceiros está preservada em
`configs/THIRD_PARTY_LICENSE_QWEN.txt`; a origem e revisão constam em
`../evidencias/template_fonte.json`. Essa cópia de licença se refere ao material
Qwen e não altera a licença do restante do projeto.

B1 e LoRA foram reexecutados, mantendo holdout, IDs de treino/validação e
hiperparâmetros. **O holdout já foi inspecionado durante o diagnóstico; esta
rodada é diagnóstica e não constitui teste cego.** Não houve busca de
hiperparâmetros, revisão humana ou conjunto independente adicional.

O artigo/repositório do MediTOD não comprovam licença de redistribuição dos
dados. Não se presume autorização por uso acadêmico. Raw, derivados e
adaptadores permanecem locais e ignorados; confirmar direitos com os titulares
é pendência. O modelo base e sua conversão MLX declaram Apache-2.0.

## Uso programático

```python
from motor.model import get_extractor

extract = get_extractor("artifacts/lora_piloto")  # uma carga por backend
acts = extract("When did the cough start?", history=[])
```

O contrato também está disponível como
`extract_turn(text, history=None, adapter_path=None)`. Sem adaptador, usa B1.
Retorna lista de `{slot, value, attributes}`; falhas lançam exceção explícita.
Um objeto `MLXExtractor` pode ser mantido pela aplicação para reutilizar a carga.

### API HTTP local com LoRA-04

Em `src/`, use o ambiente MLX acima e o adaptador concluído em
`artifacts/lora04/melhor`. Instale as dependências da API em um diretório
próprio para poder usar o mesmo ambiente Python durante o treino.

```sh
uv pip install --python .venv/bin/python --target .venv/api-deps -r requirements-api.txt
HF_HUB_OFFLINE=1 PYTHONPATH=.venv/api-deps .venv/bin/python -m uvicorn motor.api:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

O servidor carrega o modelo uma vez na inicialização. Use o cache local do
modelo base ou defina `CMAS_MODEL_PATH` com o caminho dos pesos locais.
Abra `http://127.0.0.1:8000/docs` ou faça uma requisição em outro terminal.

```sh
curl --fail-with-body http://127.0.0.1:8000/extract \
  -H 'Content-Type: application/json' \
  -d '{"text":"When did the cough start?","history":[]}'
```

Envie uma fala em `text`. O campo opcional `history` aceita uma lista de objetos
com `speaker` (`doctor`, `student` ou `patient`) e `text`. O motor considera as
duas falas mais recentes. A resposta contém `acts`, uma lista de objetos com
`slot`, `value` e `attributes`. Uma extração válida pode retornar `{"acts":[]}`.
Entradas inválidas retornam HTTP 422. Uma saída inválida do modelo retorna HTTP
500 com o código de erro do motor em `detail.code`.

#### Devolutiva do avaliador: `POST /feedback`

O mesmo servidor carrega, na inicialização, o avaliador formativo definido pelo perfil em
`FEEDBACK_PROFILE` (padrão: `configs/feedback_avaliador_base.json`, modelo base sem adaptador).
O endpoint recebe a saída de `motor.anamnese`, que já contém o diálogo inteiro, e devolve a devolutiva
do avaliador. O classificador não é executado de novo.

```sh
.venv/bin/python -m motor.anamnese examples/anamnese_revisada.json \
  --roteiro examples/roteiro_respiratorio.json > artifacts/classificacao.json
jq '{classificacao: .}' artifacts/classificacao.json \
  | curl --fail-with-body http://127.0.0.1:8000/feedback -H 'Content-Type: application/json' -d @-
```

| Campo | Obrigatório | Uso |
|---|---|---|
| `classificacao` | sim | JSON produzido por `motor.anamnese` |
| `roteiro`, `rubrica` | não, sempre em par | Sem eles, o servidor usa `configs/feedback_casos.json` pelo `roteiro_id` |
| `transcricao_completa` | não (`true`) | Com `false`, as ausências ficam inconclusivas |
| `modo` | não (padrão do perfil) | `hibrido`, `texto` ou `regras` |

A resposta 200 traz `status` (`preliminar`, `preliminar_com_revisao` ou `cobertura` no modo regras),
`avaliacao`, `niveis_por_dimensao`, `feedback_formativo` e `proveniencia` (hashes dos insumos, origem da
rubrica, perfil e adaptador). Entrada inválida retorna 422. Uma falha do avaliador retorna 500, com o motivo em
`detail.code` (`saida_avaliador_invalida`, `contexto_excedido` ou `falha_avaliador`) e a cobertura do roteiro
em `detail.resumo_roteiro`. A saída do modelo não é reparada nem gerada de novo.

Cada endpoint carrega sua própria cópia do Qwen3-4B (cerca de 2,1 GiB cada). Numa medição local com o
avaliador sozinho, o prompt do exemplo teve 2.624 tokens e o pico de memória do MLX ficou em 2,99 GiB.
Com os dois modelos carregados e pouca memória livre, o Metal falhou por falta de memória durante a
geração, e a API retornou 500 `falha_avaliador`; com 7% de memória livre no sistema, isso ocorreu também com o avaliador sozinho. O traceback fica no log do servidor. Para servir só um dos endpoints, defina `API_ENDPOINTS`
(`extract`, `feedback` ou `extract,feedback`, o padrão). Um endpoint desativado retorna 503.

```sh
API_ENDPOINTS=feedback HF_HUB_OFFLINE=1 PYTHONPATH=.venv/api-deps .venv/bin/python -m uvicorn motor.api:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

Uma devolutiva faz até duas gerações de 2.048 tokens e ocupa o servidor durante a chamada; mantenha `--workers 1`.

## Classificar uma anamnese revisada em português

O motor recebe texto com papéis marcados, preserva os intervalos na transcrição original
e usa a base de classificação por trecho com o CMAS bilíngue padronizado. Consulte o [guia de execução e avaliação](../docs/classificacao-piloto-pt.md).

O classificador usa texto com os falantes revisados (`student` ou `patient`). Em cada trecho,
identifica `pergunta`, `resposta`, `relato_espontaneo` ou `outra_fala`. O extrator CMAS
detalha as perguntas do estudante e o roteiro do caso organiza os itens investigados.

Execute a partir de `src/`, com o ambiente acima e o checkpoint bilíngue local.

```sh
.venv/bin/python -m motor.anamnese examples/anamnese_revisada.json \
  --roteiro examples/roteiro_respiratorio.json
```

No JSON de entrada, `dialogue_id` identifica a entrevista e `turns` contém as falas em ordem,
cada uma com `id`, `speaker` e `text`. Use `qualidade: "interrompida"` ou `"inaudivel"` para
assinalar falas cujo texto ficou incompleto. No roteiro, cada item tem `id` e `slot`. `value`, quando
informado, delimita o conceito CMAS em inglês. `attributes` indica os aspectos exigidos para
considerar aquele item investigado. Um item específico prevalece sobre um item genérico do mesmo `slot`.

`status_tipo` e `status_cmas` distinguem classificações válidas de falhas. `atos_cmas: null`
acompanha os estados `nao_aplicavel` e `inconclusivo`, enquanto `[]` corresponde a uma extração
válida e vazia. O resumo liga os itens às falas que os sustentam. Uma falha numa fala potencialmente
investigativa deixa inconclusivos os itens cuja cobertura ainda estava indeterminada.

### Reproduzir a configuração por fala com LoRA-04

```sh
.venv/bin/python -m motor.turn_type fit --artifact artifacts/pt-v1/tipo.json \
  --output artifacts/pt-v1/ajuste_tipo.json
.venv/bin/python -m motor.turn_type evaluate --artifact artifacts/pt-v1/tipo.json \
  --output artifacts/pt-v1/teste_tipo.json
.venv/bin/python -m motor.anamnese examples/anamnese_revisada.json \
  --roteiro examples/roteiro_respiratorio.json --type-model artifacts/pt-v1/tipo.json \
  --adapter artifacts/lora04/melhor
```

### Classificação por trecho

O corpus `examples/anamneses_trechos_pt/` inclui diálogos contrastantes em português brasileiro.
O candidato classifica os trechos na ordem da fala e usa as duas unidades anteriores disponíveis como contexto.
Para treinar e comparar com o classificador por fala, execute a partir de `src/`:

```sh
.venv/bin/python -m motor.segment_type fit --dataset examples/anamneses_trechos_pt \
  --artifact artifacts/pt-trechos-v2/tipo.json --report artifacts/pt-trechos-v2/ajuste.json
.venv/bin/python -m motor.segment_type evaluate --dataset examples/anamneses_trechos_pt \
  --artifact artifacts/pt-trechos-v2/tipo.json --report artifacts/pt-trechos-v2/avaliacao.json \
  --predictions artifacts/pt-trechos-v2/predicoes.json
```

Os padrões usam `artifacts/pt-v1/tipo.json` como referência e
`examples/anamneses_trechos_criticos.jsonl` como suíte crítica. A comparação e o treino dos tipos rodam em CPU.
Para inspecionar o candidato na aplicação, informe seu caminho com `--type-model` e o adaptador com `--adapter` em `motor.anamnese`.
A saída acrescenta `trechos` a cada fala. Os índices `inicio` e `fim` fatiam o texto original em Python,
com `inicio` incluso e `fim` exclusivo. No resumo, `evidencias_trechos` rastreia cada item ao ID e intervalo de origem.
Uma fala pode ter `status_cmas` inconclusivo e ainda trazer os atos válidos de seus outros trechos.

A comparação classifica os mesmos diálogos novos com os três métodos. O relatório mede também se as perguntas do
estudante seriam encaminhadas ao CMAS. A avaliação de qualidade dos rótulos CMAS traduzidos é uma etapa própria.

### Repetir o experimento de extração em português

```sh
.venv/bin/python -m motor.prepare_pt plan --output data/pt-v1
.venv/bin/python -m motor.prepare_pt audit --output data/pt-v1 --limit 180 --batch-size 16
.venv/bin/python -m motor.prepare_pt translate --output data/pt-v1
```

`audit` gera `validation_error_review.jsonl` para revisar 50 erros do LoRA‑04 na validação.
`translate` salva o progresso localmente e pode ser retomado no mesmo diretório. Acompanhe
os textos e IDs selecionados em `translation_review.jsonl`, confira negações, referências e
atributos e salve as traduções conferidas em outro JSONL com `dialogue_id`, `uid`,
`source_sha256` e `translation`. Para casos que falharem na tradução, inclua a correção no mesmo arquivo.

```sh
.venv/bin/python -m motor.prepare_pt build --output data/pt-v1 --reviewed data/pt-v1/revisadas.jsonl
for variant in natural_en balanced_en balanced_pt; do
  .venv/bin/python -m motor.experiment_pt train --data data/pt-v1 --variant "$variant" || break
done
.venv/bin/python -m motor.experiment_pt select --data data/pt-v1 \
  --independent examples/anamneses_pt/test.jsonl \
  --type-model artifacts/pt-v1/tipo.json
.venv/bin/python -m motor.experiment_pt evaluate --data data/pt-v1 \
  --independent examples/anamneses_pt/test.jsonl \
  --type-model artifacts/pt-v1/tipo.json
```

Use um novo nome de rodada ao alterar dados, configuração ou revisão. Repetir um treino interrompido
arquiva a tentativa anterior e permite reaproveitar as outras rodadas concluídas. Separe os resultados históricos
em inglês, os dados traduzidos e os diálogos simulados originalmente em português. As anotações
originais dos exemplos simulados são provisórias até revisão independente. Os textos traduzidos,
predições e adaptadores permanecem em `data/` e `artifacts/`, fora do Git.
