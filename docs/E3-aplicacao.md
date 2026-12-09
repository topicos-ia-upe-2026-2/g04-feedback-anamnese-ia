# E3 · Protótipo de feedback de anamnese em português

**Grupo G04** · Leonardo Marcelo e André Lucas

O estudante fornece uma transcrição revisada da entrevista, com os papéis de estudante e paciente identificados, e seleciona um roteiro de caso. O protótipo segmenta a transcrição, classifica cada trecho e gera um resumo da cobertura do roteiro em JSON. Cada item identificado aponta as falas e os intervalos de caracteres que sustentam a avaliação. Trechos inaudíveis, falantes indefinidos ou falhas do extrator podem tornar um item inconclusivo.

## Como executar

Em `src/`, use macOS com Apple Silicon, Python 3.12 e as dependências de `requirements-ml.txt`. O perfil padrão verifica os hashes dos artefatos. Ele usa a revisão do Qwen3-4B-Instruct-2507 quantizado em 4 bits e o checkpoint bilíngue do passo 700. O perfil registra os caminhos locais esperados. Os pesos base vêm do Hugging Face. A receita de preparação, revisão das traduções e treino do adaptador está documentada, com os dados traduzidos e os adaptadores mantidos em armazenamento local conforme a decisão D6. [Ambiente](../src/README.md#ambiente-e-execução) · [Receita bilíngue](classificacao-piloto-pt.md#reproduzir-o-treino-e-a-comparação) · [Perfil](../src/configs/cmas_candidato_nomes_v4.json) · [Licença e distribuição](decisoes.md)

```sh
.venv/bin/python -m motor.anamnese examples/classificacao_piloto/anamnese.txt \
  --roteiro examples/roteiro_respiratorio.json
```

Uma segunda entrada aceita JSON com as falas e os papéis. A API local oferece `POST /extract` para demonstrar a extração de uma fala com o LoRA-04. O fluxo completo com o perfil bilíngue e o roteiro roda pela CLI. [Exemplo de entrada JSON](../src/examples/anamnese_revisada.json) · [API e exemplo HTTP](../src/README.md#api-http-local-com-lora-04)

## O que o CMAS faz no protótipo

O *Comprehensive Medical Attribute Schema* (CMAS) é o esquema de anotação do MediTOD. O projeto o aplica às perguntas do entrevistador como atos `inquire`, com categoria (`slot`), conceito (`value`) e atributos investigados (`attributes`). “Quanto tempo dura a tosse?” pode produzir `symptom`, `cough` e `duration check`. O roteiro pode assim distinguir uma checagem de presença de uma investigação de duração. [Artigo-base](https://doi.org/10.18653/v1/2024.emnlp-main.936)

1. O classificador por trecho distingue pergunta, resposta, relato espontâneo e outra fala. O extrator recebe as perguntas do estudante com o contexto.
2. O Qwen ajustado com LoRA emite os atos em JSON. O perfil recupera referências na mesma fala em casos como “E quanto tempo dura?”, pode repetir a extração com um conceito explícito e revisa alguns atributos quando há pistas claras.
3. O dicionário v4 padroniza nomes por categoria, como `dyspnea` e `shortness of breath`, preservando os atos originais em `atos_cmas_brutos` quando há ajuste. A comparação com o roteiro é determinística e conserva o vínculo com a transcrição. [Motor](../src/motor/anamnese.py) · [Perfil em português](classificacao-piloto-pt.md)

## Resultados

| Recorte | Sistema | F1 conceito ou item | F1 atributo |
|---|---|---:|---:|
| Teste histórico em inglês, 1.014 falas | B0 · regras | 0,182 | 0,070 |
| Mesmo teste em inglês | B1 · Qwen sem ajuste | 0,125 | 0,010 |
| Mesmo teste em inglês | LoRA-04 | 0,634 | 0,372 |
| Validação do piloto em português, 8 diálogos e 32 perguntas | LoRA-04 com dicionário v4 | 0,467 | 0,286 |
| Mesma validação em português | Perfil bilíngue padronizado | 1,000 | 1,000 |

O teste histórico em inglês foi reservado na E2. Nele, o LoRA-04 obteve 99,5% de JSON válido e 1,887 s por fala. No piloto em português, os dois sistemas usaram o mesmo classificador por trecho e o dicionário v4. Ambos encaminharam 32 perguntas e deram 32 saídas válidas. O perfil bilíngue acertou 32/32 perguntas por inteiro, ante 10/32 do LoRA-04. O piloto orientou a construção das regras e a escolha do perfil. A diferença mede o efeito combinado do ajuste bilíngue e do tratamento de contexto nessa validação. [Teste histórico](experimentos.md#partição-de-teste-completa) · [Comparação em português](experimentos.md#cmas-padronizado-e-lora-04-com-o-dicionário-v4)

### Exemplos de sucesso e falha

- Na execução do protótipo com o exemplo de transcrição acima e o checkpoint bilíngue real, o motor processou 10 trechos e extraiu CMAS com saída válida em quatro. O roteiro marcou medicamentos como investigado e apontou o trecho de origem. O resumo sinalizou avaliação inconclusiva devido a uma fala inaudível e a dois trechos com baixa confiança de classificação.

- Em um ensaio local do `POST /extract` com LoRA-04, “Entendi. Obrigado por me contar” retornou `[]`, como esperado, mesmo com uma pergunta clínica no histórico. O tempo registrado foi de 4,15 s.
- No mesmo ensaio, a pergunta composta sobre frequência e duração da dor de cabeça, náusea e incômodo com a luz recuperou apenas o conceito `headache` e o atributo `frequency check`. O tempo registrado foi de 10,75 s. Esses ensaios são exemplos diagnósticos com referências manuais.

### Tradução e melhoria em andamento

O primeiro treino pareado conservou os mesmos alvos CMAS e traduziu 500 falas e seus contextos para compor 1.000 exemplos bilíngues. A preparação verifica alinhamento, negação, números, unidades e limites do tokenizer. A continuação com 1.200 exemplos elevou o F1 de atributo de 0,213 para 0,337 na seleção com 160 falas traduzidas, com F1 de conceito estável em 0,523. Esse checkpoint caiu no piloto de desenvolvimento de 1,000/1,000 para 0,733/0,680 em conceito e atributo. Na rodada de 3.000 exemplos, o passo 1.000 alcançou 0,608 de F1 de conceito e 0,424 de atributo em 361 falas traduzidas. O protótipo usa o perfil de 700 passos por padrão. A comparação do candidato com o passo 700 e o LoRA-04 segue o protocolo por perfis. [Experimentos e métricas](experimentos.md#continuação-do-cmas-com-3000-exemplos) · [Protocolo por perfis](classificacao-piloto-pt.md#comparação-do-candidato-de-3000-exemplos)

## Pendências para a entrega final

- Concluir a anotação independente de 24 diálogos fictícios, conciliar as fichas e avaliar o perfil em português após congelar a referência. [Protocolo de conciliação](revisao-piloto-conciliacao.md)
- Realizar um teste de tarefa com um representante do público-alvo. A entrevista inicial da E1 embasou o problema e precede o protótipo.
- Integrar a transcrição de áudio e medir latência do fluxo completo. A E3 demonstra o estágio que começa na transcrição revisada.
