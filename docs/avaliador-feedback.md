# Avaliador formativo de anamnese

O avaliador recebe o JSON completo e a transcrição preservada pelo CARE-MediTOD. A rubrica descreve comportamentos observáveis para um caso simulado de Semiologia. A devolutiva cita as falas que sustentam os itens observados e registra o escopo revisado ao apontar uma omissão. Cada ação de melhoria traz uma formulação para praticar na próxima entrevista. A rubrica respiratória do exemplo e seus critérios de prioridade são provisórios, sujeitos à revisão de preceptores.

## Demonstração local

Em `src/`, use o mesmo ambiente Python/MLX do classificador. O Qwen3-4B é carregado do cache local. A geração no MLX requer acesso ao Metal.

```sh
export HF_HUB_OFFLINE=1
mkdir -p artifacts/feedback-demo

.venv/bin/python -m motor.anamnese examples/anamnese_revisada.json \
  --roteiro examples/roteiro_respiratorio.json \
  > artifacts/feedback-demo/classificacao.json

.venv/bin/python -m motor.feedback \
  --classificacao artifacts/feedback-demo/classificacao.json \
  --roteiro examples/roteiro_respiratorio.json \
  --rubrica configs/rubrica_feedback_respiratorio_v1.json \
  --perfil-cmas configs/cmas_candidato_nomes_v4.json \
  > artifacts/feedback-demo/devolutiva.json
```

Use o registro de perfil da execução que produziu a classificação. Para comparar o R5, gere outro JSON com `motor.anamnese --cmas-profile configs/cmas_candidato_escopo_r5.json` e informe esse perfil à CLI de feedback. `--modo texto` mantém a transcrição e a rubrica no prompt e retira as pistas do classificador. `--modo regras` funciona em CPU e entrega a cobertura por regras, usada como baseline experimental.

Informe `--transcricao-incompleta` quando a gravação ou transcrição tiver sido cortada. Uma falha de extração tem tratamento distinto de fala inaudível ou falante indefinido. A rubrica usa as três primeiras ou últimas falas como janela mínima para julgar a qualidade do registro de abertura e encerramento. Para os demais critérios, um problema na transcrição torna as ausências inconclusivas. O avaliador ainda pode reconhecer comportamentos comprovados por falas utilizáveis.

Na versão 2, o avaliador faz uma segunda leitura dos critérios temporais, das possíveis omissões e dos critérios que ficaram sem evidência válida. A segunda chamada usa o avaliador selecionado e recebe apenas a transcrição e a rubrica. Ele procura a ação do estudante na fala original. Em perguntas temporais, um dia, mês ou ocasião marca o início. Uma quantidade de tempo investiga a duração. Se a fala citada sustenta o outro eixo ou a conferência falha, a saída sinaliza revisão. Uma omissão só gera sugestão de melhoria depois de confirmada nessa segunda leitura.

A saída `preliminar` inclui os níveis por dimensão e o feedback. Em `preliminar_com_revisao`, os critérios com evidências inválidas ficam inconclusivos e o restante pode ser consultado. A saída `revisao_necessaria` preserva a cobertura anterior e reporta a falha de geração, de esquema ou de orçamento de contexto. A validação automática confere IDs, papéis e intervalos. A correspondência semântica entre o comentário e a fala exige conferência humana.

## API local

`POST /feedback` (em `motor/api.py`) recebe o JSON de `motor.anamnese` e devolve a mesma saída da CLI, com a
proveniência calculada sobre os objetos recebidos. Roteiro e rubrica vêm do registro
`src/configs/feedback_casos.json` ou, juntos, da própria requisição; a resposta indica a origem em
`proveniencia.origem_rubrica`. Uma falha do avaliador retorna HTTP 500 com o motivo e a cobertura do roteiro.
Uso e exemplos em [`src/README.md`](../src/README.md#devolutiva-do-avaliador-post-feedback).

O avaliador usado pela API é definido por um perfil. O padrão, `configs/feedback_avaliador_base.json`, usa o
modelo base no modo híbrido, porque nenhum adaptador de feedback foi aprovado em teste. Depois de selecionar e
congelar um adaptador (seção seguinte), crie um perfil próprio, fora do repositório enquanto o adaptador for local:

```json
{
  "versao": 1,
  "id": "feedback-lora-<rodada>",
  "modo_padrao": "hibrido",
  "adaptador": "artifacts/<rodada>/selecionado",
  "adaptador_sha256": {"adapter_config.json": "<sha256>", "adapters.safetensors": "<sha256>"},
  "registro_teste": "artifacts/feedback-registro-teste-<rodada>.json"
}
```

Os caminhos são relativos a `src/`. Suba o servidor com `FEEDBACK_PROFILE=<caminho do perfil>`. Se os hashes do
adaptador divergirem, o servidor não inicia; ele não volta para o modelo base sem aviso.

## Comparar os baselines e preparar o LoRA

A rodada respiratória inicial está em `src/data/feedback-preceptores-v1/`. A pasta contém
os pacotes offline para os preceptores e o manifesto para importar as revisões, comparar
os perfis, preparar o treino e congelar o teste. Consulte o [guia da rodada local](../src/data/feedback-preceptores-v1/LEIA-ME.md).

Use um diretório local em `src/data/` para as transcrições simuladas e referências. O manifesto registra os caminhos relativos ao próprio arquivo. Cada diálogo contém `dialogue_id`, `familia`, `particao` (`treino`, `validacao` ou `teste`), `roteiro`, `classificacoes` e `referencia`. Informe `transcricao_completa: false` para gravações parciais. A raiz contém `perfis_cmas`, um mapa de nomes para arquivos de perfil, e a rubrica padrão `rubrica`. Uma linha pode apontar para sua própria rubrica com `rubrica`.

`classificacoes` mapeia cada perfil para a classificação produzida sobre a mesma transcrição. `referencia` aponta para um JSON com `revisores` e `avaliacao`. Para o teste, registre dois revisores independentes e uma nota de `conciliacao`. A avaliação registra, por ID de critério, `estado`, `nivel`, `falas` (IDs como strings) e `justificativa`. Preserve o registro das avaliações independentes no diretório local. Variantes de um mesmo caso têm a mesma `familia` e pertencem à mesma partição.

1. Calibre a rubrica com preceptores. Planeje 60 diálogos de treino, 15 de validação e 30 de teste. Inclua acertos, omissões, relatos espontâneos, ruídos e erros reais de extração.
2. Compare os baselines em validação e selecione o perfil CMAS. Registre a quantidade de saídas utilizáveis, kappa quadrático, MAE, latência e falsas omissões. A ausência no baseline de regras representa a ausência de evidência na cobertura e serve para medir erros de cascata.
3. Prepare os pares supervisionados a partir da classificação real e da referência revisada. Treine com a receita inicial e selecione o checkpoint pela comparação em validação. A receita de 120 passos e contexto de treino de 8.192 tokens é um ponto de partida experimental.

```sh
manifesto=data/feedback/manifesto.json
perfil=r5

.venv/bin/python -m motor.feedback_experiment comparar \
  --manifesto "$manifesto" --saida artifacts/feedback-validacao-v1

.venv/bin/python -m motor.feedback_experiment preparar \
  --manifesto "$manifesto" --perfil "$perfil" --saida data/feedback-supervisionado-v1

.venv/bin/python -m motor.feedback_experiment configurar-treino \
  --dataset data/feedback-supervisionado-v1 --receita configs/lora_feedback_v1.yaml \
  --saida artifacts/feedback-lora-v1

.venv/bin/python -m motor.train --worker artifacts/feedback-lora-v1/runtime.yaml \
  --evidence artifacts/feedback-lora-v1
```

Para avaliar um checkpoint intermediário, coloque uma cópia de seu `adapter_config.json` e dos pesos selecionados com o nome `adapters.safetensors` em um diretório próprio. Repita `comparar --particao validacao --perfil "$perfil" --adaptador <diretorio>` em uma saída nova. Use o kappa médio das dimensões com estimativa disponível para ordenar os candidatos em validação, acompanhado da cobertura de pontuação, da detecção de omissões críticas e da quantidade de alarmes incorretos. Congele o perfil, o adaptador escolhido e os hashes antes de abrir o teste.

```sh
adaptador=artifacts/feedback-lora-v1/checkpoint-selecionado
registro=artifacts/feedback-registro-teste-v1.json

.venv/bin/python -m motor.feedback_experiment congelar \
  --manifesto "$manifesto" --perfil "$perfil" --adaptador "$adaptador" --saida "$registro"

.venv/bin/python -m motor.feedback_experiment comparar \
  --manifesto "$manifesto" --particao teste --perfil "$perfil" --adaptador "$adaptador" \
  --registro "$registro" --saida artifacts/feedback-teste-v1
```

Verifique com preceptores se os trechos citados sustentam as justificativas. Peça a estudantes e preceptores notas de 1 a 5 para clareza e utilidade das ações. Registre esses resultados de auditoria humana junto do relatório experimental. Promova o adaptador se melhorar a concordância frente ao baseline híbrido com qualidade de evidência e detecção de omissões críticas preservadas. Exija zero falsas omissões críticas no teste piloto. Mantenha transcrições, referências, previsões e pesos em armazenamento local.

## Conjunto diversificado v2

A rodada v1 usava um único conjunto de perguntas do estudante por partição (17 falas únicas em cada uma) e três estruturas fixas de entrevista. Uma prova com quatro entrevistas escritas fora desse modelo mostrou que o LoRA v1 não generaliza para outras redações. O gerador `motor.feedback_cases` substitui esses casos para o próximo treino:

- cada formulação do estudante e cada componente da fala da pessoa pertencem a uma única partição, de modo que o teste usa redações ausentes do treino e da validação;
- ordem dos blocos, transições, pistas da pessoa, pedidos administrativos, ruído e cortes são sorteados por diálogo;
- todos os critérios têm exemplos de nível 3, e os casos difíceis têm rótulo explícito: relato espontâneo sem retomada, relato confirmado, pergunta sobre o tempo de outro sintoma, jargão e pista ignorada.

Os rótulos são derivados das ações registradas pelo gerador e passam pela mesma validação de evidência e de ausência do avaliador. Continuam sendo referências assistidas, sem revisão humana. As contagens por partição e critério ficam em `src/data/feedback-diverso-v2/estatisticas.json`, e a reprodução está no `LEIA-ME.md` da pasta.

```sh
.venv/bin/python -m motor.feedback_cases --saida data/feedback-diverso-v2
```

## Guardas de evidência revisadas

As guardas conferem, sem o modelo, se a fala citada sustenta o critério de início, duração ou alergia. Elas também procuram contraevidência antes de uma omissão ser aceita. Medidas nas falas do conjunto v2, as guardas da versão anterior rejeitavam evidências válidas com frequência e aceitavam o tempo de outros sintomas como tempo da tosse. Três mudanças:

- **Sujeito da pergunta.** Uma pergunta sem sujeito explícito vale para a queixa principal, a menos que a fala anterior traga outro sintoma ou doença; nesse caso, a pergunta vai para revisão. Falas sobre remédios e reações não mudam o foco no contexto, mas mudam quando estão na própria pergunta («Desde quando você toma esse remédio?»).
- **Formulações temporais.** Início passa a reconhecer «o dia em que a tosse apareceu», «Começou quando?», «quando ela começou» e confirmações como «Começou no domingo mesmo?». Duração aceita quantificadores («umas três semanas») e confirmações («a tosse já tem doze dias»). A lista de outros sintomas inclui cansaço, nariz, rouquidão, catarro, ouvido e garganta.
- **Alergia.** Conta a pergunta sobre reação a remédio sem a palavra «alergia» («Algum remédio já te fez mal, com coceira?»), a combinação de alergia e remédio em orações vizinhas da mesma fala, nomes de medicamentos e a confirmação de uma alergia a remédio que a pessoa relatou. Alergia alimentar ou ambiental continua sem contar.

O ajuste usou só as falas de treino e validação. O teste foi medido uma vez, depois do ajuste.

| Teste v2 (40 diálogos) | Antes | Depois |
|---|---:|---:|
| Perguntas de início aceitas | 9/20 | 16/20 |
| Perguntas de duração aceitas | 20/27 | 23/27 |
| Perguntas sobre o tempo de outro sintoma aceitas como tosse | 4 | 0 |
| Perguntas de alergia aceitas | 24/24 | 24/24 |

As oito rejeições restantes no teste vêm de perguntas sem sujeito feitas logo depois de a pessoa falar de outro sintoma ou doença. Elas seguem para revisão. As quatro entrevistas de prova escritas fora do gerador passam em 12 de 12 verificações de guarda. As contagens e os hashes estão em [`evidencias/avaliador_feedback/guardas_v2.json`](../evidencias/avaliador_feedback/guardas_v2.json). Esta medição avalia as guardas isoladas, não o avaliador completo, e os rótulos vêm do gerador, sem revisão humana. A mudança altera o hash de `motor/feedback.py`; resultados do LoRA v1 foram obtidos com a versão anterior.
