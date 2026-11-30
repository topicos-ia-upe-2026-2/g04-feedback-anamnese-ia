# Guia de revisão dos diálogos simulados

Preencha `ficha-de-revisao.json` individualmente, seguindo a ordem de `pacote_cego.json`. Cada ficha contém os mesmos 24 diálogos fictícios. Trabalhe apenas com os arquivos do seu pacote. Guarde dúvidas para a conciliação. Preserve `dialogue_id`, `contrast_group`, a ordem das falas e os campos `id`, `text`, `source_role` e `source_quality`, quando presente.

## Como anotar

- Em cada fala, defina `speaker` como `student`, `patient` ou `null` se o falante estiver indefinido. Use `source_role` como pista da transcrição. Acrescente `qualidade` igual a `inaudivel` ou `interrompida` quando toda a fala estiver afetada. Isole um marcador de ruído quando o restante da fala puder ser anotado.
- Preencha `trechos` com `inicio`, `fim` e `tipo`. Conte caracteres Unicode a partir de zero e use o fim exclusivo, como em `text[inicio:fim]` em Python 3. Cubra todo o texto em ordem e sem sobreposições, deixando apenas espaços entre trechos. Mantenha a pontuação que pertence ao trecho e exclua espaços delimitadores. Separe funções distintas e conserve negações, decimais, abreviações e citações.
- Use `pergunta` para pedidos de informação, autorização ou esclarecimento, inclusive pedidos indiretos. Use `resposta` quando o trecho responde à pergunta anterior. Use `relato_espontaneo` para conteúdo clínico iniciado pelo paciente que não responde à pergunta. Use `outra_fala` para transições, saudações e organização. Use `null` para trecho cujo conteúdo ou falante ficou indisponível.
- Inclua `acts` somente nas perguntas do estudante. Para cada investigação, registre `slot`, `value` em inglês e `attributes` com os rótulos abaixo. Use `value: ""` quando a categoria estiver clara e o conceito estiver em aberto. Use `acts: []` para uma pergunta sem investigação clínica. Uma pergunta pode investigar vários conceitos. Registre apenas os atributos solicitados. Uma pergunta de presença pode ter `attributes: []`.
- Marque `contextual: true` quando for necessário recuperar uma referência em outro trecho ou fala. Acrescente `same_turn: true` se o referente estiver em um trecho anterior da própria fala. Omita os campos quando a condição correspondente estiver ausente.
- Mantenha a mesma família de contraste para qualquer tradução, repetição ou paráfrase de um diálogo.

## Rótulos CMAS

| Categoria em português | Código `slot` |
|---|---|
| Sintoma geral | `symptom` |
| Antecedente pessoal | `medical history` |
| Hábito | `habit` |
| Medicamento | `medication` |
| Exposição | `exposure` |
| Antecedente familiar | `family history` |
| Residência | `residence` |
| Viagem | `travel` |
| Sintoma dermatológico | `symptom (dermatology)` |
| Exame | `medical test` |
| Ocupação | `occupation` |
| Outro item de investigação | `other` |
| Informação básica | `basic information` |

| O que a pergunta solicita | Código em `attributes` |
|---|---|
| Momento em que ocorreu | `when check` |
| Desde quando ocorre | `since when check` |
| Quanto tempo dura ou durou | `duration check` |
| Com que frequência ocorre | `frequency check` |
| Localização no corpo | `location check` |
| Lugar em que algo ocorreu ou foi feito | `where check` |
| Fator desencadeante, de melhora ou de piora | `ana factors check` |
| Descrição da sensação ou do achado | `characteristics check` |
| Evolução ao longo do tempo | `progression check` |
| Repercussão na rotina | `impact check` |
| Situação ou estado | `status check` |
| Resposta a uma intervenção | `response to check` |
| Valor ou medida | `value check` |
| Cor | `color check` |
| Volume | `volume check` |
| Modo como algo é feito | `how check` |
| Destino | `destination check` |
| Contato ou exposição | `exposure check` |
| Outro detalhe solicitado | `other check` |

Exemplos fora do pacote. “Posso abrir a janela?” é uma pergunta que recebe `acts: []` quando serve à organização da entrevista. “Quanto tempo durou a rouquidão?” pede `duration check`. “Desde quando você está rouco?” pede `since when check`. “A rouquidão piorou desde a semana passada?” pede `progression check` porque investiga mudança ao longo do tempo.

## Como devolver

Preencha `reviewer_id` com um pseudônimo exclusivo. Ao concluir, confirme a autoria humana e a independência com `human: true` e `blind: true`. O campo `source_sha256` já contém o hash do pacote de origem. Devolva a ficha JSON em UTF-8 e envie observações à coordenação em separado, citando `dialogue_id/turn_id`.

O exemplo abaixo mostra o formato de uma ficha concluída. A ficha real deve manter todos os diálogos em `dialogues`.

```json
{
  "reviewer_id": "revisor-a",
  "human": true,
  "blind": true,
  "source_sha256": "<sha256 do pacote cego>",
  "dialogues": [
    {
      "dialogue_id": "exemplo",
      "contrast_group": "exemplo",
      "turns": [
        {
          "id": "1",
          "text": "E a tosse?",
          "source_role": "student",
          "speaker": "student",
          "trechos": [
            {
              "inicio": 0,
              "fim": 10,
              "tipo": "pergunta",
              "acts": [{"slot": "symptom", "value": "cough", "attributes": []}]
            }
          ]
        }
      ]
    }
  ]
}
```
