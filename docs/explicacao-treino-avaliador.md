# Como treinamos o modelo que avalia a anamnese

Texto de apoio para a apresentação. Explica, em linguagem simples, como o **avaliador formativo** foi construído e
treinado, de onde veio cada escolha e o que ainda não foi comprovado. Todos os números vêm dos arquivos de evidência
indicados ao final.

---

## 1. Em uma frase

O avaliador lê a entrevista que o estudante fez, confere cada item de uma **rubrica** (abertura, início da tosse,
alergias, encerramento…) e devolve um feedback dizendo **o que foi bem feito, o que ficou parcial e o que faltou**,
sempre apontando a fala que comprova cada afirmação.

> **Analogia para a plateia:** é como um preceptor que assiste à entrevista com uma ficha na mão. Para cada linha da
> ficha, ele marca "fez", "fez em parte" ou "não fez" e anota *em que momento* viu isso acontecer.

---

## 2. Onde o avaliador entra no sistema

```
áudio ─▶ transcrição ─▶ CLASSIFICADOR ─▶ AVALIADOR ─▶ feedback para o estudante
                        (o que cada        (julga a entrevista
                         pergunta           inteira com a rubrica)
                         investigou)
```

- O **classificador** (treinado antes, no MediTOD) olha fala por fala e diz o que cada pergunta investigou.
- O **avaliador** olha a entrevista **inteira**, junto com a rubrica e as pistas do classificador, e escreve o
  julgamento final.

**Por que dois modelos?** Saber *o que uma pergunta investigou* é diferente de julgar *se a entrevista foi boa*.
Separar as tarefas permite medir os erros de cada etapa sem misturá-los.

---

## 3. O problema que motivou o avaliador

| O que observamos | Fonte |
|---|---|
| A professora de semiologia relatou que falta retorno individual: o que o estudante acertou, o que precisa melhorar e o que deixou de investigar. | Entrevista com a cliente (`evidencias/entrevista_cliente.md`) |
| A observação direta do estudante pelo preceptor é rara no dia a dia clínico. | Spencer (2003); Cheung et al. (2019); Alex et al. (2024) |
| Estudantes e médicos se autoavaliam mal: a autoavaliação concorda pouco com o desempenho observado. | Blanch-Hartigan (2011); Davis et al. (2006) |
| Feedback bem feito melhora conhecimento, atitudes e habilidades, desde que seja específico e baseado no que foi observado. | Bastos e Castro et al. (2021); van de Ridder et al. (2015) |

Conclusão de projeto: o feedback precisa ser **específico** (por critério), **observável** (citando a fala) e
**formativo** (dizendo como praticar). O sistema **não diagnostica, não prescreve e não recomenda conduta**.

---

## 4. A rubrica: o "gabarito" do avaliador

**Em duas palavras: critérios de avaliação.** É a lista de comportamentos que o estudante deveria mostrar na
entrevista. O modelo confere cada um deles.

### 4.1 Os 11 critérios

| Bloco | Critério | O que o estudante deve fazer | Prioridade |
|---|---|---|---|
| Abertura e encerramento | Abertura | Apresentar-se e convidar a pessoa a contar o motivo da consulta | essencial |
| | Encerramento | Resumir a história e perguntar se a pessoa quer corrigir ou acrescentar algo | essencial |
| História da doença atual (tosse) | Início | Perguntar quando a tosse começou | essencial |
| | Duração | Perguntar há quanto tempo a tosse está presente | essencial |
| | Sintomas associados | Perguntar o que veio junto com a tosse | complementar |
| Contexto | Antecedentes | Perguntar sobre doenças anteriores ou em acompanhamento | essencial |
| | Medicamentos | Perguntar sobre remédios em uso | essencial |
| | **Alergias** | Perguntar sobre alergia a medicamentos | **crítica** |
| Estrutura | Progressão | Aprofundar a queixa antes de mudar de assunto | essencial |
| Centrado na pessoa | Escuta e clareza | Falar de forma compreensível e responder aos pedidos da pessoa | essencial |
| | SIFE | Explorar sentimentos, ideias, impacto no dia a dia ou expectativas | complementar |

Para cada critério o modelo dá uma nota:

- **exemplar (3)** ou **adequado (2)**: fez;
- **parcial (1)**: começou, mas faltou uma parte;
- **ausente (0)**: não fez;
- **inconclusivo**: o registro não permite decidir;
- **não aplicável**: só nos critérios que permitem essa opção.

Ele sempre cita a fala que comprova a nota. **Sem fala que comprove, não há crédito.**

Cada critério também traz **por que importa** ("O início situa a queixa na história da pessoa") e **como
praticar**, uma frase-modelo que vira a sugestão para o estudante.

**Por que comportamentos observáveis?** Porque só se avalia com justiça o que se pode apontar na transcrição. É
também o que a literatura de raciocínio clínico recomenda observar (Haring et al., 2017).

### 4.2 O que é a HDA

**HDA é a História da Doença Atual.** É a parte da anamnese em que o estudante investiga a fundo a queixa que
trouxe a pessoa à consulta. Primeiro vem a **queixa principal** ("Vim porque estou tossindo"). Depois, na HDA, o
estudante reconstrói a história dessa queixa:

- **início:** quando começou?
- **duração:** há quanto tempo está assim?
- **características:** como é (seca, com catarro)?
- **intensidade e frequência:** é forte? Toda hora?
- **o que melhora ou piora;**
- **sintomas associados:** veio junto febre, falta de ar?
- **evolução:** está melhorando, piorando ou igual?
- **o que já fez:** tomou algum remédio, procurou atendimento?

> **Analogia:** a queixa principal é o título; a HDA é a história contada do começo até hoje.

Na rubrica do projeto, a HDA cobre só **três** desses pontos: início, duração e sintomas associados. É um recorte
do protótipo.

### 4.3 Por que "história da tosse"?

Porque a rubrica foi montada para **um caso específico**: o caso de demonstração, em que a queixa principal é
**tosse**. Por isso os critérios da HDA viraram "quando a tosse começou" e "há quanto tempo dura".

Por que tosse:

- é uma queixa comum e fácil de entender, boa para um primeiro protótipo;
- começar com **um único caso** permitiu gerar dados, treinar e medir de forma controlada;
- os áudios simulados usados no projeto (Fareez et al.) são, em sua maioria, de casos respiratórios. *(Confirmar
  essa proporção no artigo antes de citar na apresentação.)*

**Em outro caso, o bloco da HDA muda.** Numa dor abdominal, os critérios seriam, por exemplo, início, localização e
o que piora ou melhora. Os outros blocos (abertura, contexto, alergias, encerramento, escuta) valem para qualquer
anamnese. O sistema já aceita um roteiro e uma rubrica por caso, mas **ainda não existe rubrica nem modelo
treinado para outro caso**.

### 4.4 O que é o SIFE

**SIFE** é uma sigla para quatro aspectos de **como a pessoa vive a doença**, e não só dos sintomas:

| Letra | Significado | Pergunta de exemplo |
|---|---|---|
| **S** | Sentimentos | "Isso tem te preocupado?" |
| **I** | Ideias | "O que você acha que pode ser essa tosse?" |
| **F** | Funcionalidade (impacto no dia a dia) | "A tosse tem atrapalhado seu sono ou seu trabalho?" |
| **E** | Expectativas | "O que você gostaria que a gente fizesse hoje?" |

É a versão em português do **FIFE** (*Feelings, Ideas, Function, Expectations*), do Método Clínico Centrado na
Pessoa.

**Por que importa:** duas pessoas com a mesma tosse podem viver a situação de formas muito diferentes. Uma teme
ser algo grave; outra só precisa de um atestado. Saber disso muda a conversa.

Na rubrica, basta explorar **pelo menos um** dos quatro aspectos. É um critério **complementar**: sua falta não
derruba a nota do bloco como uma falta essencial ou crítica derrubaria.

### 4.5 O que é o Método Clínico Centrado na Pessoa

O **Método Clínico Centrado na Pessoa (MCCP)** é uma forma de conduzir a consulta olhando **para a pessoa, e não só
para a doença**. Foi proposto por Moira Stewart e colegas (Universidade de Western Ontario, Canadá) e é muito usado
no ensino médico e na medicina de família.

A ideia central separa duas coisas que acontecem ao mesmo tempo:

- **a doença:** o que o médico investiga (sintomas, exames, diagnóstico);
- **a experiência da doença:** o que a pessoa vive (medos, crenças, impacto, expectativas).

Uma boa consulta cuida das duas. Os quatro componentes do método são:

1. **explorar a saúde, a doença e a experiência da doença** (aqui entra o SIFE);
2. **entender a pessoa como um todo:** família, trabalho, cultura, momento de vida;
3. **elaborar um plano em conjunto:** acordo sobre o problema, os objetivos e os papéis;
4. **fortalecer a relação** entre profissional e pessoa: confiança, empatia, continuidade.

| Só centrado na doença | Centrado na pessoa |
|---|---|
| "Desde quando? Tem febre? Catarro?" | Pergunta isso **e também** "O que te preocupa nessa tosse?" e "Está atrapalhando seu trabalho?" |

No projeto, o MCCP inspira o bloco **"abordagem centrada na pessoa"** (escuta e clareza, SIFE). A avaliação cobre só
o que aparece na **entrevista** (componente 1 e parte do 4). O plano conjunto fica de fora, porque o sistema não
avalia conduta.

### 4.6 Como a rubrica é definida no sistema

A rubrica **não fica dentro do modelo**. Ela é um **arquivo JSON**, enviado ao modelo junto com a entrevista a cada
avaliação. O treino ensinou o modelo a *ler* uma rubrica nesse formato e julgar a entrevista com ela.

Estrutura genérica:

```json
{
  "id": "nome-da-rubrica",
  "roteiro_id": "caso-ao-qual-ela-pertence",
  "criterios": [
    {
      "id": "nome_do_criterio",
      "dimensao": "um dos 5 blocos fixos",
      "prioridade": "critica | essencial | complementar",
      "observavel": "O que o estudante precisa fazer, visível na fala",
      "exemplar": "Como seria uma execução excelente",
      "por_que_importa": "Motivo, mostrado ao estudante",
      "como_praticar": "Frase-modelo para treinar",
      "item_roteiro": "(opcional) item do roteiro do caso",
      "atributo": "(opcional) aspecto específico, ex.: início, duração",
      "janela": "(opcional) abertura | encerramento",
      "permite_nao_aplicavel": false
    }
  ]
}
```

| Fixo para qualquer caso | Muda a cada caso |
|---|---|
| As 5 dimensões: toda rubrica precisa cobrir as cinco | Os critérios em si ("início da tosse", "localização da dor") |
| As 3 prioridades: crítica, essencial, complementar | O texto de cada critério e as frases para praticar |
| As notas possíveis: 3, 2, 1, 0, inconclusivo, não aplicável | Qual critério é crítico |

| Campo | Quem usa | Para quê |
|---|---|---|
| `observavel`, `exemplar` | o modelo | Decidir a nota |
| `prioridade` | o código | Calcular a nota do bloco (falta crítica zera o bloco) e ordenar as ações de melhoria |
| `por_que_importa`, `como_praticar` | o código | Montar o feedback; **não vão para o modelo** |
| `item_roteiro`, `atributo` | o código | Ligar o critério ao que o classificador encontrou |
| `janela` | o código | Julgar abertura e encerramento só pelas primeiras ou últimas falas |
| `permite_nao_aplicavel` | o modelo e o código | Permitir "não se aplica" quando a situação não ocorreu |

Antes de usar uma rubrica, o sistema confere se ela é válida: cobre as 5 dimensões, não repete IDs, usa
prioridades conhecidas e aponta só para itens que existem no roteiro do caso.

### 4.7 Quem fornece a rubrica

- **Hoje:** o **próprio grupo do projeto** escreveu a rubrica (`configs/rubrica_feedback_respiratorio_v1.json`).
  Ela é **provisória**: não há registro de que a cliente ou algum preceptor a tenha escrito ou aprovado.
- **No uso real:** o **professor ou preceptor de semiologia**, que sabe o que espera do estudante em cada caso e
  quais faltas são graves. O plano prevê calibrar a rubrica com preceptores antes de confiar nas notas.
- **Tecnicamente, na API `/feedback`:** a rubrica vem do **registro do servidor** (`configs/feedback_casos.json`,
  pelo identificador do caso) ou é **enviada na requisição**, junto com o roteiro. Isso permite que um professor
  teste uma rubrica nova sem mexer no sistema. A resposta informa a origem em `origem_rubrica`.

> **Em uma frase:** o modelo **não inventa** os critérios; ele aplica a rubrica que recebe. Quem define o que é uma
> boa entrevista são as pessoas: hoje, o grupo; no futuro, os preceptores.

---

## 5. Os dados de treino: entrevistas fictícias

### Por que não usamos entrevistas reais?

- Gravações reais de estudantes com pacientes exigem consentimento e autorização, que ainda não temos.
- O MediTOD, usado no classificador, não traz julgamentos de qualidade da entrevista. Ele anota o *conteúdo* das
  perguntas, não se a entrevista foi bem conduzida.

Por isso **geramos entrevistas fictícias** do caso respiratório (tosse), com acertos e erros planejados.

### Primeira rodada (v1)

- **105 diálogos**, organizados em **35 famílias** (variações do mesmo caso).
- Divisão: **60 treino / 15 validação / 30 teste**.
- **Por que famílias?** Variações de um mesmo caso ficam todas na mesma partição. Assim o modelo não "vê a prova"
  durante o treino.

### Segunda rodada (v2, conjunto diversificado)

Ao testar a v1 com quatro entrevistas escritas de outro jeito, vimos que **o modelo não generalizava**: tinha
decorado o jeito de escrever das entrevistas de treino. A v2 corrige isso:

| Partição | Famílias | Diálogos | Para que serve |
|---|---:|---:|---|
| Treino | 40 | 160 | Ensinar o modelo |
| Validação | 10 | 40 | Escolher o melhor ponto do treino |
| Teste | 10 | 40 | Medir uma única vez, no fim |

O que muda na v2:

- **Cada frase do estudante só aparece em uma partição.** O teste usa redações que o modelo nunca viu.
- **A estrutura é sorteada** em cada diálogo: ordem dos blocos, transições, pistas do paciente, pedidos
  administrativos, ruído e cortes na gravação.
- **Casos difíceis rotulados de propósito**: paciente que conta algo sem ser perguntado, pergunta sobre o tempo de
  *outro* sintoma, uso de jargão, pista do paciente ignorada pelo estudante.
- Treino com **11 transcrições incompletas** e **13 diálogos com ruído**, para o modelo aprender a dizer
  "inconclusivo" em vez de acusar uma falta que talvez não exista.

> **Analogia:** na v1 o aluno estudou sempre pela mesma lista de exercícios e decorou as respostas. Na v2 trocamos
> os enunciados e cada lista cai só em uma etapa: estudo, simulado ou prova.

### De onde vêm as "respostas certas"?

O gerador sabe o que cada fala fictícia faz (por exemplo, "esta pergunta investiga a duração"). A referência é
**derivada dessas ações por construção** e passa pelas mesmas regras de evidência do avaliador.

**Limite honesto:** são referências **assistidas por IA, sem revisão humana**. Nenhum número medido com elas
representa concordância com preceptores.

---

## 6. O modelo e o treino

### Modelo de partida

**Qwen3-4B-Instruct-2507**, quantizado em 4 bits, o mesmo modelo-base do classificador.

| Por quê | Fonte |
|---|---|
| Cabe nos 16 GiB do computador do grupo (Apple M5) e roda localmente, sem enviar dados para a nuvem | Decisão D3 (`docs/decisoes.md`) |
| Licença Apache-2.0, que permite uso acadêmico e redistribuição | Qwen (2025) |
| Segue instruções e responde em JSON, em vários idiomas, incluindo português | Qwen (2025) |

### Técnica: LoRA

Em vez de reescrever os 4 bilhões de parâmetros do modelo, o **LoRA** treina um pequeno "módulo adicional" que
corrige o comportamento do modelo original. O adaptador final ocupa **cerca de 2,5 MB**.

> **Analogia:** em vez de reescrever o livro inteiro, colamos post-its em algumas páginas. O livro continua igual,
> e os post-its mudam a forma de ler.

Fontes: Hu et al. (2022), LoRA; Dettmers et al. (2023), ajuste sobre modelo quantizado (decisão D4).

### Configuração (igual na v1 e na v2)

| Parâmetro | Valor | Em linguagem simples |
|---|---|---|
| Camadas ajustadas | 8 | Só as últimas camadas recebem os post-its |
| Onde o LoRA entra | projeções Q e V da atenção | As partes que decidem "para onde olhar" no texto |
| Rank / escala | 8 / 10 | Tamanho e força do ajuste: pequenos de propósito |
| Taxa de aprendizagem | 0,00003 | Passos curtos, para não apagar o que o modelo já sabe |
| Lote | 1 diálogo por passo | Uma entrevista inteira de cada vez |
| Contexto máximo | 8.192 tokens | Cabem a entrevista inteira, a rubrica e as pistas do classificador |
| Máscara do prompt | ligada | O modelo aprende só a **resposta**, não a copiar a pergunta |
| Dropout | 0,05 | Um pouco de "ruído" para não decorar |
| Semente | 317 | Torna o treino reproduzível |

**Limite honesto:** não houve busca de hiperparâmetros. A receita é um **ponto de partida experimental**
documentado (`configs/lora_feedback_v1.yaml` e `v2.yaml`).

### O que o modelo aprende a responder

Para cada critério, um objeto como:

```json
{"hda_duracao": {"decisao": "adequado", "falas": ["5"], "justificativa": "Perguntou há quantos dias a tosse dura."}}
```

As decisões possíveis são *exemplar, adequado, parcial, ausente, inconclusivo* e *não aplicável*. A resposta que
não segue esse formato é tratada como **erro explícito**: não consertamos o JSON nem pedimos para o modelo tentar de
novo.

---

### O que o modelo recebe a cada avaliação

O avaliador **não recebe só os rótulos do classificador**. Ele recebe a **entrevista inteira**, com o texto de cada
fala, **mais a rubrica** e, como pista, o que o classificador encontrou. O JSON da classificação já traz o texto de
todas as falas; por isso ele basta como entrada da API. Mas o avaliador **decide pelo texto da entrevista**.

O código monta duas mensagens:

**1. A instrução**, a mesma em toda avaliação. Em resumo:

- dar feedback formativo ao estudante de Semiologia;
- a transcrição decide: uma lacuna no classificador não prova omissão;
- relato espontâneo do paciente não conta como ação do estudante;
- não diagnosticar nem prescrever;
- para cada critério, responder a decisão, as falas que a comprovam e uma justificativa curta.

**2. Os dados do caso**, num JSON:

| Parte | Conteúdo |
|---|---|
| `roteiro` | Os itens do caso (tosse, medicamentos, alergias…) |
| `criterios` | A rubrica: o observável e o exemplar de cada critério |
| `falas` | **Todas as falas, em ordem.** As do estudante vêm com ID, texto e as pistas do classificador (tipo da fala e atos CMAS). As do paciente vêm só com o texto, como contexto |
| `falas_validas_do_estudante` | Os IDs que o modelo pode citar como evidência |
| `transcricao_completa` | Se a gravação foi cortada (aí ausências viram "inconclusivo") |
| `resumo_roteiro` | O que o classificador achou que foi coberto, item por item |

### O papel do avaliador

Ele faz **uma coisa só: julgar cada critério da rubrica**, citando a fala que comprova o julgamento. Todo o resto é
**código, sem IA**:

- conferir se as falas citadas existem e são do estudante;
- fazer a **segunda leitura** antes de aceitar uma omissão: o modelo é chamado de novo, recebendo **só a
  transcrição e a rubrica, sem as pistas do classificador**;
- aplicar as regras de evidência de início, duração e alergia;
- calcular a nota de cada bloco;
- montar o feedback final, com pontos fortes e até 3 ações de melhoria.

> **Analogia:** o modelo é o preceptor que marca a ficha. O código é a coordenação, que confere se cada marcação tem
> prova, calcula as notas e escreve o boletim.

### Como ele aprendeu a avaliar

1. **Ele já chega sabendo ler.** O Qwen3-4B veio pré-treinado em muito texto: entende português, segue instruções
   e responde em JSON. Sem nosso treino ele já tenta avaliar, mas erra o formato e as regras com frequência. Na
   v1, deu saída completa em só 17 de 30 casos.
2. **Nós o ajustamos com exemplos.** Cada exemplo de treino era um par: na **entrada**, exatamente o pacote acima
   (instrução, rubrica e entrevista fictícia classificada); na **saída esperada**, o JSON com a decisão certa de
   cada critério. Com 60 pares na v1 e 160 na v2, ele aprendeu o padrão: tempo de *outro* sintoma não dá crédito à
   tosse, relato espontâneo não conta como ação do estudante, gravação cortada pede "inconclusivo".
3. **O resultado da v1:** saída no formato certo em 30 de 30 casos e 297 de 330 julgamentos iguais ao gabarito.

O modelo não "sabe" medicina melhor depois do treino. Ele aprendeu a **aplicar esta rubrica** do jeito que o
gabarito mostrava, e esse gabarito ainda **não foi revisado por preceptores**.

---

## 7. Como escolhemos o "ponto certo" do treino

O treino salva cópias do adaptador em vários pontos (checkpoints). A regra para escolher **foi fixada antes de ver
os resultados** e **nunca usa o teste**.

### v1

- Pontos possíveis: passos 30 e 60 (60 passos = uma passagem pelos 60 diálogos de treino).
- Critério: menor perda nos 15 diálogos de validação.

| Modelo | Perda na validação |
|---|---:|
| Qwen sem treino | 0,997 |
| Passo 30 | 0,194 |
| Passo 60 (**escolhido**) | 0,070 |

### v2: regra mais exigente

Aprendemos que **perda baixa não garante bom julgamento**. Isso já tinha ocorrido no classificador: o modelo
passava a responder "nada encontrado" no meio do treino, mesmo com perda baixa. Por isso, na v2:

- pontos possíveis: passos 80, 160 e 240;
- métrica principal: **quantos dos 440 julgamentos** (40 diálogos × 11 critérios) coincidem com a referência,
  rodando o avaliador completo;
- restrição: **zero falsas omissões críticas**, ou seja, nunca dizer que o estudante não perguntou sobre alergias
  quando ele perguntou;
- proibido usar: a perda, o último passo por padrão ou a partição de teste.

---

## 8. As camadas de segurança em volta do modelo

O modelo sozinho não decide tudo. O avaliador tem três camadas para evitar o erro mais grave: **acusar o estudante
de uma falta que ele não cometeu**.

1. **A transcrição manda.** As pistas do classificador ajudam a localizar perguntas, mas uma falha do
   classificador não vale como prova de omissão.
2. **Segunda leitura.** Antes de dizer "faltou", o avaliador relê a transcrição original sem as pistas do
   classificador e confirma a ausência.
3. **Guardas de evidência sem IA.** Regras simples conferem se a fala citada realmente fala de início, de duração
   ou de alergia da **tosse**, e não do tempo de outro sintoma. No teste v2 das guardas:

| Teste v2 (40 diálogos) | Antes do ajuste | Depois |
|---|---:|---:|
| Perguntas de início aceitas | 9/20 | 16/20 |
| Perguntas de duração aceitas | 20/27 | 23/27 |
| Tempo de outro sintoma aceito como tosse (erro) | 4 | 0 |
| Perguntas de alergia aceitas | 24/24 | 24/24 |

Quando há ruído na gravação ou transcrição cortada, a resposta vira **inconclusivo**, não **ausente**.

---

## 9. Resultados até agora (exploratórios)

Comparação da v1 nos **30 diálogos de teste**, contra a referência assistida:

| Sistema | Saídas completas | Julgamentos que coincidem | Faltas críticas detectadas | Falsos alarmes críticos |
|---|---:|---:|---:|---:|
| Só regras (sem IA) | por regras | 135/330 | 0/11 | 0 |
| Qwen sem treino | 17/30 | 197/330 | 1/11 | 0 |
| **Qwen + LoRA v1** | **30/30** | **297/330** | **11/11** | **0** |

**Como ler esse resultado:** o treino ensinou o modelo a sempre responder no formato certo e a encontrar a falta
crítica de alergia nesses casos. **Mas** esses 30 diálogos vêm de apenas 10 famílias sintéticas, e 22 das 183
falas do estudante no teste eram idênticas a falas do treino. Foi isso que nos levou a criar a v2.

**Situação da v2:** o treino de 240 passos terminou (perda na validação de 0,131 no passo 160 e de 0,106 no passo
240). **A escolha do checkpoint pela regra da seção 7 e o teste ainda não foram feitos.** Por isso a API usa hoje o
**modelo-base**, e não um adaptador treinado.

---

## 10. Exemplo de retorno

**Caso:** a entrevista de demonstração.

1. Estudante: "Boa tarde, fique à vontade."
2. Paciente: "Vim porque estou tossindo bastante."
3. Estudante: "Quando a tosse começou?"
4. Paciente: "Começou no domingo."
5. Estudante: "E a tosse já dura quantos dias?"
6. Paciente: "Quatro dias. Posso beber água?"
7. Estudante: "Claro. Você está usando algum medicamento?"
8. Paciente: "Não, nenhum medicamento."
9. Estudante: "Obrigada. Vou anotar aqui."

O JSON abaixo é uma **ilustração escrita à mão, não uma saída medida do modelo**. O formato e os campos são os
reais; as decisões são as esperadas para esse caso. Trechos foram resumidos com `…`.

```json
{
  "dialogue_id": "demonstracao-respiratoria",
  "roteiro_id": "demonstracao-respiratoria-v1",
  "rubrica_id": "semiologia-respiratoria-v1",
  "versao": 2,
  "modo": "hibrido",
  "status": "preliminar",

  "avaliacao": {
    "abertura": {
      "estado": "parcial", "nivel": 1,
      "justificativa": "Convidou a pessoa a falar, mas não se apresentou.",
      "evidencias": [{"id": "1", "speaker": "student", "text": "Boa tarde, fique à vontade."}]
    },
    "hda_inicio": {
      "estado": "abordado", "nivel": 2,
      "justificativa": "Perguntou quando a tosse começou.",
      "evidencias": [{"id": "3", "speaker": "student", "text": "Quando a tosse começou?"}]
    },
    "hda_duracao": {
      "estado": "abordado", "nivel": 2,
      "justificativa": "Perguntou há quantos dias a tosse dura.",
      "evidencias": [{"id": "5", "speaker": "student", "text": "E a tosse já dura quantos dias?"}]
    },
    "medicamentos": {
      "estado": "abordado", "nivel": 2,
      "justificativa": "Perguntou sobre o uso de medicamentos.",
      "evidencias": [{"id": "7", "speaker": "student", "text": "Claro. Você está usando algum medicamento?"}]
    },
    "alergias": {
      "estado": "ausente", "nivel": 0,
      "justificativa": "Não perguntou sobre alergia a medicamentos.",
      "evidencias": [],
      "escopo_revisado": {"de_fala_id": "1", "ate_fala_id": "9"}
    },
    "encerramento": {
      "estado": "ausente", "nivel": 0,
      "justificativa": "Encerrou sem resumir o relato.",
      "evidencias": [],
      "escopo_revisado": {"de_fala_id": "1", "ate_fala_id": "9"}
    },
    "…": "um item para cada um dos 11 critérios"
  },

  "niveis_por_dimensao": {
    "abertura_vinculo_encerramento": 1,
    "profundidade_hda": 2,
    "completude_contextual": 0,
    "estrutura_progressao": 2,
    "abordagem_centrada_pessoa": 2
  },

  "feedback_formativo": {
    "pontos_fortes": [
      {"criterio_id": "hda_inicio", "comentario": "Perguntou quando a tosse começou.",
       "evidencias": [{"id": "3", "speaker": "student", "text": "Quando a tosse começou?"}]},
      {"criterio_id": "hda_duracao", "comentario": "Perguntou há quantos dias a tosse dura.",
       "evidencias": [{"id": "5", "speaker": "student", "text": "E a tosse já dura quantos dias?"}]}
    ],
    "acoes_de_melhoria": [
      {
        "criterio_id": "alergias",
        "prioridade": "critica",
        "o_que_ocorreu": "Não perguntou sobre alergia a medicamentos.",
        "por_que_importa": "A entrevista precisa registrar alergias a medicamentos relatadas pela pessoa.",
        "como_praticar": "Você tem ou já teve alguma alergia a medicamento?",
        "evidencias": [],
        "escopo_revisado": {"de_fala_id": "1", "ate_fala_id": "9"}
      },
      {
        "criterio_id": "abertura",
        "prioridade": "essencial",
        "o_que_ocorreu": "Convidou a pessoa a falar, mas não se apresentou.",
        "por_que_importa": "Apresentar-se e abrir espaço para o relato ajuda a entender o que trouxe a pessoa à consulta.",
        "como_praticar": "Sou estudante de Medicina e vou conversar com você sobre o que está sentindo. O que trouxe você aqui hoje? …",
        "evidencias": [{"id": "1", "speaker": "student", "text": "Boa tarde, fique à vontade."}]
      },
      {
        "criterio_id": "encerramento",
        "prioridade": "essencial",
        "o_que_ocorreu": "Encerrou sem resumir o relato.",
        "por_que_importa": "Confirmar o resumo permite corrigir mal-entendidos e recuperar informações importantes.",
        "como_praticar": "Posso confirmar o que entendi até aqui? Ficou faltando algo que você queira acrescentar?",
        "evidencias": [],
        "escopo_revisado": {"de_fala_id": "1", "ate_fala_id": "9"}
      }
    ]
  },

  "resumo_roteiro": ["… cobertura vinda do classificador, item por item …"],
  "latencia_s": 0.0,
  "proveniencia": {"perfil_avaliador": "base", "origem_rubrica": "registro", "…": "hashes dos insumos e do modelo"}
}
```

`latencia_s` aparece como 0.0 só porque é um exemplo; numa resposta real ela traz o tempo medido.

**Como ler:**

- **`avaliacao`**: a nota de cada critério, com a fala que a comprova.
- **`niveis_por_dimensao`**: a nota de cada bloco. Se um critério **crítico** faltou, o bloco inteiro fica 0; por
  isso "contexto" ficou 0, por causa das alergias.
- **`feedback_formativo`**: o que o estudante lê. Traz os pontos fortes e **no máximo 3 ações de melhoria**, das mais
  graves para as menos graves, cada uma com o que aconteceu, por que importa e uma frase pronta para praticar.
- **`escopo_revisado`**: quando o modelo diz "faltou", informa que releu a entrevista da fala 1 à fala 9 antes de
  concluir.

Se o modelo não devolver uma resposta válida, a API retorna **HTTP 500** com o motivo e só a cobertura do roteiro,
sem feedback.

---

## 11. O que ainda falta (e o que não afirmamos)

- **Revisão humana:** dois preceptores independentes devem julgar os casos de teste, e a concordância deve ser
  medida com kappa. Nenhum número acima mede concordância com especialistas.
- **Calibrar a rubrica** com preceptores.
- **Selecionar e testar o LoRA v2** uma única vez, depois de congelar o checkpoint e os hashes.
- **Entrevistas reais**, apenas com consentimento e autorização.
- Não afirmamos validação clínica, eficácia pedagógica nem aprovação do professor.

---

## 12. Perguntas prováveis da plateia

**"Por que não usaram o ChatGPT ou outro modelo grande?"**
Porque os dados são entrevistas de saúde e devem ficar no computador do grupo. Um modelo de 4B roda localmente em
16 GiB e pode ser ajustado com LoRA.

**"O modelo pode inventar que o aluno perguntou algo?"**
Ele precisa citar a fala, e o sistema confere se esse ID existe e se a fala é do estudante. As guardas conferem o
conteúdo dos critérios de tempo e de alergia. Para os demais critérios, a correspondência entre o comentário e a
fala ainda exige conferência humana.

**"Se os dados são fictícios, isso funciona com alunos reais?"**
Ainda não sabemos. Os dados fictícios servem para ensinar o formato e os casos difíceis. A prova real exige
revisão de preceptores e gravações autorizadas, e isso está no plano.

**"Por que a perda caiu tanto e mesmo assim vocês não confiam nela?"**
Porque a perda mede se o modelo imita o texto de referência, não se o julgamento está certo. No classificador
vimos um colapso com perda baixa. Por isso a v2 escolhe pelo acerto dos julgamentos e exige zero falsas omissões
críticas.

**"Quem decide o que é uma boa entrevista: o modelo ou as pessoas?"**
As pessoas. O modelo aplica a rubrica que recebe; hoje a rubrica foi escrita pelo grupo e ainda será calibrada
com preceptores.

**"O modelo só olha o resultado do classificador?"**
Não. Ele recebe a entrevista inteira, com o texto de todas as falas. As pistas do classificador ajudam a
localizar perguntas, mas a transcrição decide, e a segunda leitura é feita sem essas pistas.

---

## Glossário rápido

| Termo | Significado |
|---|---|
| **Rubrica** | Lista de comportamentos esperados na entrevista, com critérios de qualidade |
| **LoRA** | Técnica que ajusta um modelo grande treinando só um pequeno módulo adicional |
| **Checkpoint** | Cópia salva do modelo em um ponto do treino |
| **Validação** | Dados usados para escolher o checkpoint; não são usados para ensinar |
| **Teste** | Dados guardados para a medição final, usados uma única vez |
| **Perda (loss)** | Quanto a resposta do modelo difere do texto de referência; quanto menor, mais parecida |
| **Falsa omissão crítica** | Dizer que o estudante não perguntou sobre alergias quando ele perguntou |
| **Referência assistida** | "Resposta certa" gerada automaticamente, ainda sem revisão humana |
| **Anamnese** | Entrevista em que o profissional colhe a história clínica da pessoa |
| **Queixa principal** | O motivo que levou a pessoa à consulta, nas palavras dela |
| **HDA** | História da Doença Atual: a investigação detalhada da queixa principal |
| **SIFE** | Sentimentos, Ideias, Funcionalidade e Expectativas da pessoa sobre o problema |
| **MCCP** | Método Clínico Centrado na Pessoa: consulta que cuida da doença e da experiência da pessoa |
| **Roteiro** | Lista dos itens do caso (tosse, medicamentos, alergias…) usada para ligar classificador e rubrica |

---

## Fontes

**Arquivos de evidência do projeto** (em `feedback-anamnese-ia/`):

- Rubrica: `src/configs/rubrica_feedback_respiratorio_v1.json`
- Receitas de treino: `src/configs/lora_feedback_v1.yaml`, `src/configs/lora_feedback_v2.yaml`
- Rodada v1: `evidencias/avaliador_feedback/lora_v1/` (`RELATORIO.md`, `selecao.json`, `protocolo-inicial.json`, `comparacao_teste_assistido.json`)
- Rodada v2: `evidencias/avaliador_feedback/lora_v2_validacao/` (protocolo e métricas de validação); o log de treino fica local
- Dados v2: `src/data/feedback-diverso-v2/LEIA-ME.md`, `estatisticas.json`
- Guardas de evidência: `evidencias/avaliador_feedback/guardas_v2.json`
- Documentação do avaliador: `docs/avaliador-feedback.md`; decisões D3 e D4: `docs/decisoes.md`
- Necessidade da cliente: `evidencias/entrevista_cliente.md`

Os arquivos em `src/artifacts/` e `src/data/` são locais e não estão no repositório público (decisão D6).

**Fontes externas a confirmar** (não estão no `referencias.bib`; a descrição vem de conhecimento geral):

- Stewart et al. *Medicina Centrada na Pessoa: transformando o método clínico* (origem do MCCP e do FIFE/SIFE).
- Fareez et al. (2022): verificar no artigo a proporção de casos respiratórios antes de citá-la.

**Referências bibliográficas** (`referencias.bib`):

- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR.
- Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS.
- Qwen Team (2025). *Qwen3 Technical Report.*
- Saley et al. (2024). *MediTOD: An English Dialogue Dataset for Medical History Taking.* EMNLP.
- Haring et al. (2017). *Observable phenomena that reveal medical students' clinical reasoning ability during expert assessment of their
  history taking: a qualitative study.*
- Spencer (2003). *Learning and teaching in the clinical environment.*
- Cheung et al. (2019). *Barriers and enablers to direct observation of trainees' clinical performance: a qualitative study using the
  Theoretical Domains Framework.*
- Alex et al. (2024). *Exploring medical student experiences with direct observation during the pediatric clerkship.*
- Blanch-Hartigan (2011). *Medical students' self-assessment of performance: results from three meta-analyses.*
- Davis et al. (2006). *Accuracy of physician self-assessment compared with observed measures of competence.*
- Bastos e Castro et al. (2021). *The use of feedback in improving the knowledge, attitudes and skills of medical
  students: a systematic review and meta-analysis.*
- van de Ridder et al. (2015). *Variables that affect the process and outcome of feedback, relevant for medical
  training: a meta-review.*
