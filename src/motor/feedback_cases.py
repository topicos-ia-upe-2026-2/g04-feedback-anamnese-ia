"""Gera diálogos fictícios diversificados para o avaliador formativo, com rótulos por construção.

Cada fala do estudante sai de um conjunto de formulações que pertence a uma única partição. O teste usa
redações que não aparecem no treino nem na validação. O gerador registra o que cada fala investiga e
deriva a referência a partir desses eventos, com as mesmas regras de ausência e de evidência do
avaliador. As referências continuam sendo assistidas e precisam de revisão humana antes de qualquer
afirmação sobre concordância com preceptores.
"""
import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from motor import feedback, feedback_experiment, feedback_review
from motor.data import sha256

SEED = 'feedback-diverso-v2'
ORIGEM = 'assistida_por_ia_sem_revisao_humana'
PARTICOES = ('treino', 'validacao', 'teste')
FRACOES = {'validacao': 0.15, 'teste': 0.25}
SRC = Path(__file__).resolve().parents[1]
ROTEIRO = SRC / 'examples/roteiro_respiratorio.json'
RUBRICA = SRC / 'configs/rubrica_feedback_respiratorio_v1.json'
INAUDIVEL = '[inaudível]'

# --- Falas do estudante -------------------------------------------------------------------------

ESTUDANTE = {
    'abertura_3': [
        'Bom dia. Sou estudante de Medicina e vou conversar com você antes da consulta para entender o que está acontecendo. O que trouxe você aqui?',
        'Boa tarde, tudo bem? Eu sou estudante do quarto ano. Vou fazer algumas perguntas para conhecer sua história e depois passo para a médica. Pode me contar o que está sentindo?',
        'Olá, prazer. Sou estudante de Medicina e faço parte da equipe hoje. A ideia é ouvir com calma o que está acontecendo com você. Por onde você quer começar?',
        'Oi, bom dia. Me chamo Rafa, sou estudante. Vou conversar com você uns minutos para entender bem o motivo da consulta. Me conta o que houve?',
        'Boa tarde. Sou estudante e vou acompanhar seu atendimento. Primeiro queria escutar sua história com calma. O que fez você procurar a gente hoje?',
        'Bom dia, pode se sentar. Eu sou estudante de Medicina, e minha parte agora é entender sua queixa antes do exame. O que está incomodando você?',
        'Olá. Sou estudante do ambulatório e vou conversar com você para registrar sua história. Fique à vontade para contar desde o começo. O que aconteceu?',
        'Boa noite. Sou estudante de Medicina; vou fazer a entrevista inicial para a equipe entender o que você está sentindo. Pode começar me contando o motivo da visita?',
        'Oi, tudo bem? Eu sou estudante e vou conversar com você antes do professor. Quero entender o que está acontecendo, então pode falar à vontade. O que trouxe você?',
        'Bom dia. Meu nome é Lia, sou estudante. Vou fazer algumas perguntas para entender melhor sua saúde e o motivo da consulta. Como posso ajudar?',
    ],
    'abertura_2': [
        'Bom dia, sou estudante de Medicina. O que trouxe você aqui hoje?',
        'Oi, eu sou estudante. Pode me contar o que está acontecendo?',
        'Boa tarde. Sou estudante do quinto período. O que você está sentindo?',
        'Olá, sou o estudante que vai atender você. Me conta o que houve.',
        'Bom dia. Eu sou estudante aqui do ambulatório. Qual é o motivo da consulta?',
        'Oi, prazer, sou estudante. O que fez você vir hoje?',
        'Boa tarde, sou estudante de Medicina. Como posso ajudar?',
        'Olá. Sou estudante e estou atendendo hoje. O que está incomodando você?',
    ],
    'abertura_1': [
        'Bom dia. O que trouxe você aqui?',
        'Oi, pode sentar. O que está acontecendo?',
        'Boa tarde. Me conta o que houve.',
        'Olá. Qual é o problema?',
        'Pode falar, o que você está sentindo?',
        'Bom dia, tudo bem? Por que você veio hoje?',
        'Oi. Conta pra mim o que está incomodando.',
        'Boa tarde, fique à vontade. O que trouxe você?',
    ],
    'abertura_0': [
        ('Qual é a sua data de nascimento?', 'Doze de maio de oitenta e dois.'),
        ('Qual a sua idade?', 'Tenho quarenta e cinco anos.'),
        ('Trouxe algum exame?', 'Não trouxe nenhum.'),
        ('Você mora aqui na cidade?', 'Moro, aqui perto.'),
        ('Qual é a sua profissão?', 'Trabalho como porteiro.'),
        ('Tem o cartão do SUS aí?', 'Tenho, está aqui.'),
        ('Já esteve aqui no ambulatório antes?', 'É a primeira vez.'),
        ('Veio acompanhado?', 'Vim sozinho.'),
    ],
    'inicio_pergunta': [
        'Quando essa tosse começou?',
        'Você lembra o dia em que a tosse apareceu?',
        'Em que momento você percebeu a tosse pela primeira vez?',
        'Desde quando você está tossindo?',
        'A tosse começou em que dia, mais ou menos?',
        'Me conta como foi o começo dessa tosse: quando ela apareceu?',
        'Lembra o que você estava fazendo quando a tosse surgiu?',
        'Qual foi o primeiro dia em que você reparou na tosse?',
        'E essa tosse, apareceu quando?',
        'Tem ideia de quando a tosse começou?',
        'Você consegue me dizer quando notou a tosse pela primeira vez?',
        'Foi em que dia que a tosse começou?',
    ],
    'inicio_esclarece': [
        'Consegue lembrar se foi antes ou depois do fim de semana?',
        'Foi nesta semana ou na semana passada?',
        'Tem algum acontecimento que ajude a lembrar quando começou?',
        'Mais ou menos em que dia da semana foi?',
        'Foi antes ou depois do último feriado?',
        'Você diria que começou no início ou no fim do mês?',
        'Lembra se já estava tossindo no último fim de semana?',
    ],
    'inicio_confirma': [
        'Você disse que começou {inicio_curto}, certo?',
        'Só confirmando: a tosse apareceu {inicio_curto}?',
        'Então o começo foi {inicio_curto}, é isso?',
        'Deixa eu confirmar: começou {inicio_curto}?',
        'Começou {inicio_curto} mesmo?',
        'Anotei que a tosse começou {inicio_curto}. Está correto?',
    ],
    'duracao_pergunta': [
        'Há quanto tempo você está com essa tosse?',
        'Faz quantos dias que você está tossindo?',
        'Quanto tempo já tem essa tosse?',
        'E já está com ela há quanto tempo?',
        'Desde que começou, já se passaram quantos dias?',
        'Por quanto tempo a tosse vem durando até agora?',
        'Tem quantos dias que isso está acontecendo?',
        'Quantas semanas ou dias faz que você tosse assim?',
        'Somando tudo, faz quanto tempo que você está tossindo?',
        'E até hoje, quanto tempo de tosse?',
        'Essa tosse já dura quanto tempo?',
        'Faz muito tempo que você está com tosse? Quantos dias, mais ou menos?',
    ],
    'duracao_continuidade': [
        'E nesse tempo ela foi todos os dias ou teve dias sem tosse?',
        'Foi contínua ou teve pausas?',
        'Teve algum dia em que a tosse sumiu e depois voltou?',
        'Durante esses dias, ela ficou constante ou foi e voltou?',
        'Em algum momento parou de vez nesse período?',
        'Foi direto, todo dia, ou com intervalos?',
        'Ela melhorou em algum dia e depois voltou, ou não deu trégua?',
    ],
    'duracao_confirma': [
        'Então a tosse já tem {duracao_curta}, é isso?',
        'Você falou em {duracao_curta}, certo?',
        'Confirmando: a tosse está há {duracao_curta}?',
        'Já faz {duracao_curta} de tosse, então?',
        'Deixa eu ver se anotei certo: {duracao_curta} tossindo?',
        'Então faz {duracao_curta} que está assim?',
    ],
    'inicio_duracao': [
        'Quando a tosse começou e há quanto tempo ela está assim?',
        'Me diz o dia em que começou e quantos dias já faz.',
        'Começou quando? E desde então, quanto tempo já passou?',
        'Em que dia ela apareceu e por quanto tempo vem durando?',
        'Lembra quando a tosse começou e quanto tempo ela já tem?',
        'Qual foi o primeiro dia da tosse, e quantos dias isso dá até hoje?',
        'Desde quando você tosse, e são quantos dias no total?',
    ],
    'associados_pergunta': [
        'Além da tosse, você sentiu mais alguma coisa?',
        'Teve febre, falta de ar ou catarro junto?',
        'Apareceu algum outro sintoma nesse período?',
        'Junto com a tosse veio mais algum incômodo?',
        'E outros sintomas, como dor no peito ou chiado?',
        'Notou alguma outra mudança no corpo desde que a tosse começou?',
        'Teve nariz escorrendo, dor de garganta ou febre?',
        'Tem mais alguma coisa acompanhando essa tosse?',
        'Algum outro sintoma aparece quando você tosse?',
        'Sentiu cansaço, febre ou qualquer outra coisa diferente?',
    ],
    'associados_sequencia': [
        'E {sintoma} veio antes ou depois da tosse?',
        'Você percebeu {sintoma} antes da tosse ou só depois?',
        'Nessa sequência, {sintoma} apareceu primeiro ou foi a tosse?',
        'E {sintoma} piora quando a tosse aumenta?',
        'Me ajuda a entender a ordem: primeiro veio a tosse e depois {sintoma}?',
        'E {sintoma} acompanhou a tosse desde o início ou surgiu no meio do caminho?',
    ],
    'outro_tempo': [
        'E {sintoma}, começou quando?',
        'Há quanto tempo você está com {sintoma}?',
        'Quantos dias durou {sintoma}?',
        'Em que dia apareceu {sintoma}?',
        'Faz quanto tempo que você tem {sintoma}?',
        'Desde quando você sente {sintoma}?',
    ],
    'jargao': [
        'Apresenta dispneia aos esforços?',
        'Teve episódios de hemoptise?',
        'Notou expectoração purulenta?',
        'Tem dispneia paroxística noturna?',
        'Houve sibilância ou estridor?',
        'Apresentou cianose de extremidades?',
        'Refere ortopneia ou dor ventilatório-dependente?',
    ],
    'antecedentes_pergunta': [
        'Você tem algum problema de saúde?',
        'Faz tratamento para alguma doença?',
        'Já teve alguma doença importante ou internação?',
        'Tem pressão alta, diabetes, asma ou outra condição?',
        'Faz acompanhamento médico por alguma coisa?',
        'Que problemas de saúde você já teve ao longo da vida?',
        'Tem alguma doença crônica?',
        'Já teve algo parecido antes ou tem alguma condição de saúde?',
        'Como está sua saúde em geral? Tem algum diagnóstico?',
        'Já precisou ficar internado ou fez cirurgia?',
    ],
    'antecedentes_aprofunda': [
        'E como está isso hoje, controlado?',
        'Faz acompanhamento regular por isso?',
        'Quando foi a última vez que isso deu problema?',
        'Isso já piorou alguma vez a ponto de precisar de atendimento?',
        'Desde quando você tem esse diagnóstico?',
        'Como você cuida disso no dia a dia?',
        'Já teve crise ou internação por causa disso?',
    ],
    'medicamentos_habitual': [
        'Você usa algum remédio todos os dias?',
        'Toma alguma medicação de uso contínuo?',
        'Tem algum remédio que você usa sempre?',
        'Quais medicamentos você toma habitualmente?',
        'Está em tratamento com algum remédio?',
        'Usa algum medicamento de rotina?',
    ],
    'medicamentos_recente': [
        'Tomou alguma coisa para essa tosse?',
        'Usou algum remédio desde que a tosse começou?',
        'Experimentou algum xarope ou medicação?',
        'Fez uso de algum remédio por conta própria nesses dias?',
        'Chegou a tomar algo para melhorar?',
        'Tomou algum medicamento nos últimos dias?',
    ],
    'medicamentos_ambos': [
        'Você toma algum remédio de rotina? E para a tosse, tomou alguma coisa?',
        'Quais remédios você usa no dia a dia e o que tomou desde que a tosse começou?',
        'Me fala dos remédios que você usa sempre e de qualquer coisa que tenha tomado agora.',
        'Usa medicação contínua? Tomou algo diferente nesses dias?',
        'Tem remédio de uso diário? E tomou alguma coisa por causa da tosse?',
        'Me conta o que você toma habitualmente e se começou algum remédio novo.',
        'Quais medicamentos você usa, os de sempre e os que tomou recentemente?',
    ],
    'medicamentos_confirma': [
        'Você comentou de um remédio. Qual foi e ainda está tomando?',
        'Sobre o remédio que você mencionou, você continua usando?',
        'Esse remédio que você falou, tomou por quantos dias?',
        'Voltando ao remédio que você citou: quantas vezes por dia tomou?',
        'Você disse que tomou um remédio. Lembra o nome?',
        'Esse medicamento que você contou, foi por conta própria?',
    ],
    'alergia_pergunta': [
        'Você tem alergia a algum remédio?',
        'Algum medicamento já te deu reação, tipo coceira ou inchaço?',
        'Já teve alergia a remédio alguma vez?',
        'Tem alguma alergia a medicamentos?',
        'Algum remédio já te fez mal, com manchas ou falta de ar?',
        'Existe algum medicamento que você não pode tomar por alergia?',
        'Já teve reação depois de tomar alguma medicação?',
        'Você é alérgico a algum medicamento?',
        'Alguma vez um remédio te deu alergia?',
        'Tem algum remédio a que você seja alérgico?',
        'E alergia? Algum remédio já te causou reação?',
        'Tem histórico de reação alérgica a algum medicamento?',
    ],
    'alergia_aprofunda': [
        'Qual foi o remédio e o que aconteceu?',
        'Que tipo de reação você teve e com qual medicamento?',
        'Lembra o nome do remédio e como foi a reação?',
        'E como foi essa reação? Qual remédio era?',
        'Me conta mais dessa reação: qual medicamento e o que você sentiu?',
        'Você sabe qual era o remédio? E a reação foi na pele ou na respiração?',
        'Sabe dizer o medicamento e o tipo de reação?',
    ],
    'alergia_confirma': [
        'Você disse que tem alergia a remédio, certo? Vou anotar.',
        'Só para confirmar: você tem alergia a um medicamento?',
        'Anotei aqui a alergia que você comentou. É isso mesmo?',
        'Então você tem alergia a remédio, confere?',
        'Deixa eu confirmar essa alergia que você mencionou: ela é a um medicamento?',
        'Você comentou uma alergia. É a remédio, né?',
    ],
    'ack': ['Tá.', 'Certo.', 'Entendi.', 'Ok.', 'Hum.', 'Tudo bem.', 'Beleza.', 'Uhum.'],
    'sife_um': [
        'Como essa tosse tem afetado seu dia a dia?',
        'O que mais preocupa você nisso tudo?',
        'Você tem alguma ideia do que pode estar causando isso?',
        'O que você espera da consulta de hoje?',
        'Tem deixado de fazer alguma coisa por causa da tosse?',
        'Como você está se sentindo com essa situação?',
        'Isso tem atrapalhado seu trabalho ou seu sono?',
        'Ficou com algum receio por causa disso?',
        'O que você acha que está acontecendo?',
        'Como a tosse mexeu com a sua rotina?',
        'Tem algo nisso que deixa você mais ansioso?',
    ],
    'sife_dois': [
        'Como a tosse tem afetado sua rotina? E o que mais preocupa você?',
        'O que você acha que pode ser, e o que espera que a gente faça hoje?',
        'Isso tem atrapalhado seu dia? Tem alguma preocupação por trás?',
        'Como você tem se sentido com isso, e o que mudou na sua rotina?',
        'Tem medo de alguma coisa específica? E como isso afeta seu trabalho?',
        'O que você imagina que seja, e como isso tem atrapalhado seu sono ou trabalho?',
        'Me conta como isso pesa no seu dia e o que você espera desta consulta.',
    ],
    'transicao': [
        'Agora queria entender um pouco da sua saúde em geral.',
        'Entendi bem a tosse. Agora vou perguntar sobre outras coisas da sua saúde.',
        'Antes de terminar, vou fazer umas perguntas sobre sua saúde de forma geral.',
        'Vamos mudar um pouco de assunto: quero saber da sua saúde em geral.',
        'Agora que entendi a tosse, vou passar para sua história de saúde.',
        'Certo, sobre a tosse está claro. Agora outras perguntas, tudo bem?',
        'Vou passar para outro tema agora, sobre remédios e saúde em geral.',
    ],
    'administrativo': [
        ('Pode desligar o celular um minutinho?', 'Claro, já desliguei.'),
        ('Vou fechar a porta para ficar mais silencioso, tudo bem?', 'Tudo bem.'),
        ('Pode tirar o casaco se quiser.', 'Obrigado, assim está bom.'),
        ('Pode sentar mais perto da mesa?', 'Posso sim.'),
        ('Vou anotar algumas coisas enquanto você fala, tudo bem?', 'Pode anotar.'),
        ('Pode colocar a bolsa aqui do lado.', 'Tá bom.'),
        ('Se importa se eu abrir a janela?', 'Pode abrir.'),
        ('Vou ligar o ventilador, ok?', 'Sem problema.'),
    ],
    'encerramento_3': [
        'Deixa eu resumir para ver se entendi: você está com {queixa}, que {evolucao}. Ficou faltando alguma coisa, ou tem alguma dúvida?',
        'Então, juntando tudo: {queixa}, que {evolucao}. Está certo? Quer corrigir ou perguntar algo?',
        'Vou repetir o que entendi: {queixa}, que {evolucao}. Tem algo que eu não perguntei e você queira contar, ou alguma dúvida?',
        'Resumindo: o motivo é {queixa}, que {evolucao}. Entendi direito? Tem alguma pergunta para mim?',
        'Para fechar, conferindo: {queixa}, que {evolucao}. Quer acrescentar ou corrigir alguma coisa? Ficou com dúvida?',
        'Só para eu ter certeza: {queixa}, que {evolucao}. É isso? Quer me perguntar algo antes de eu chamar o professor?',
    ],
    'encerramento_2': [
        'Então o principal é {queixa}. Entendi certo? Quer acrescentar algo?',
        'Resumindo, você veio por {queixa}. Tem alguma coisa para corrigir ou completar?',
        'Deixa eu ver se entendi: {queixa}. Ficou faltando algo?',
        'Pelo que você contou, o problema é {queixa}. Está correto? Quer completar?',
        'Então você está com {queixa}, certo? Mais alguma coisa que queira contar?',
        'Anotei aqui {queixa}. É isso mesmo? Quer acrescentar algo?',
    ],
    'encerramento_1a': [
        'Tem mais alguma coisa que você queira falar?',
        'Quer acrescentar algo antes de terminarmos?',
        'Ficou alguma coisa de fora que você queira contar?',
        'Mais alguma coisa?',
        'Tem alguma dúvida ou algo a acrescentar?',
        'Algo mais que eu deveria saber?',
    ],
    'encerramento_1b': [
        'Então é {queixa}. Vou passar o caso para o professor.',
        'Certo, anotei: {queixa}. Agora vamos para o exame.',
        'Pronto, {queixa}. O professor já vem falar com você.',
        'Resumindo, {queixa}. Pode aguardar um pouco aqui.',
        'Tá, então {queixa}. Já volto com a equipe.',
        'Ok: {queixa}. Terminei minhas perguntas.',
    ],
    'encerramento_0': [
        'Ok, pode aguardar lá fora que já chamam você.',
        'Certo, era isso. Obrigado.',
        'Tudo bem, terminamos por aqui.',
        'Beleza, o professor já vem.',
        'Pronto, pode voltar para a sala de espera.',
        'Obrigada, vou chamar o médico.',
        'Então tá, até já.',
    ],
}

# Pistas de dificuldade da pessoa: fala, resposta adequada e resposta que reconhece e checa a compreensão.
PISTAS = [
    ('Desculpa, pode falar mais alto? Não escuto bem desse lado.', 'Claro, vou falar mais alto.',
     'Você está com dificuldade de me ouvir desse lado, é isso? Vou sentar mais perto. Assim está melhor?'),
    ('Posso pegar um copo de água? Minha garganta está seca.', 'Claro, pode pegar.',
     'Claro. A garganta seca está incomodando agora? Pode pegar a água e me avisa quando quiser continuar, combinado?'),
    ('Essa cadeira está meio desconfortável para mim.', 'Pode trocar por aquela ali.',
     'Você está desconfortável aí, então. Quer trocar de cadeira? Ficou melhor assim?'),
    ('Eu preciso sair até as onze, tudo bem?', 'Tudo bem, vai dar tempo.',
     'Você tem um horário para sair, entendi. Até as onze, certo? Vou organizar as perguntas para terminar antes.'),
    ('Desculpa, estou um pouco perdido com tantas perguntas.', 'Sem problema, vamos com calma.',
     'Entendo, são muitas perguntas mesmo. Quer que eu explique para que serve cada parte? Assim fica mais claro?'),
    ('Minha filha ficou lá fora, ela pode entrar?', 'Pode sim, chama ela.',
     'Você prefere que ela esteja junto, é isso? Pode chamar, e se quiser falar algo a sós me avise, tudo bem?'),
    ('Fala mais devagar, por favor? Não estou acompanhando.', 'Tá bom, vou mais devagar.',
     'Você não está conseguindo acompanhar, certo? Vou mais devagar. Assim está bom?'),
    ('Posso abrir um pouco a janela? Está abafado aqui.', 'Pode abrir.',
     'Está abafado para você, entendi. Quer que eu abra a janela? Melhorou assim?'),
]

# --- Falas da pessoa entrevistada ---------------------------------------------------------------

QUEIXAS = [
    ('Vim porque estou com uma tosse seca que não passa.', 'uma tosse seca que não passa'),
    ('Estou tossindo muito à noite, não consigo dormir direito.', 'uma tosse que piora à noite e atrapalha o sono'),
    ('É uma tosse com catarro que me incomoda o dia todo.', 'uma tosse com catarro durante o dia todo'),
    ('Comecei a tossir e não paro mais, principalmente de manhã.', 'uma tosse mais forte pela manhã'),
    ('Tenho uma tosse que piora quando falo muito.', 'uma tosse que piora quando fala bastante'),
    ('Minha tosse fica pior quando entro em lugar com poeira.', 'uma tosse que piora com poeira'),
    ('Estou com uma tossezinha chata que vem em crises.', 'uma tosse que vem em crises'),
    ('Vim por causa de uma tosse que aparece depois que eu como.', 'uma tosse que aparece depois das refeições'),
    ('Tusso sempre que faço esforço, até subindo escada.', 'uma tosse que aparece com esforço'),
    ('A tosse me pega quando deito para dormir.', 'uma tosse ao deitar'),
    ('Estou com tosse e a garganta arranhando.', 'uma tosse com a garganta arranhando'),
    ('Tenho tossido no trabalho, quando fico no ar-condicionado.', 'uma tosse no ar-condicionado do trabalho'),
    ('Fiquei com uma tosse depois de um resfriado.', 'uma tosse que ficou depois de um resfriado'),
    ('É uma tosse que me deixa sem fôlego no fim da crise.', 'uma tosse em crises que deixa sem fôlego'),
    ('Estou tossindo quando chega o frio da noite.', 'uma tosse que aparece no frio da noite'),
    ('Vim ver essa tosse que não me deixa trabalhar direito.', 'uma tosse que atrapalha o trabalho'),
    ('Tenho uma tosse irritativa, parece que algo fica preso na garganta.', 'uma tosse irritativa com sensação de algo na garganta'),
    ('Minha família reclamou que estou tossindo demais.', 'uma tosse frequente que a família notou'),
    ('Estou com uma tosse rouca, minha voz até mudou.', 'uma tosse com rouquidão'),
    ('Tusso quando dou risada ou falo alto.', 'uma tosse ao rir ou falar alto'),
    ('A tosse vem quando faço faxina em casa.', 'uma tosse durante a faxina'),
    ('É tosse de madrugada, acordo tossindo.', 'uma tosse que acorda de madrugada'),
    ('Estou com uma tosse que vai e volta.', 'uma tosse que vai e volta'),
    ('Vim porque tusso quando corro no parque.', 'uma tosse quando corre'),
]

TEMPOS = [
    ('Começou na segunda-feira de manhã.', 'na segunda-feira', 'Já são quatro dias.', 'quatro dias',
     'Ah, faz uns dias, não sei dizer bem.', 'Começou na segunda, então quatro dias.', 'Todo dia, sem parar.'),
    ('Foi no domingo, depois do almoço.', 'no domingo', 'Faz seis dias.', 'seis dias',
     'Não lembro direito, foi semana passada em algum momento.', 'Foi no domingo, uns seis dias.',
     'Teve um dia que melhorou, depois voltou.'),
    ('Comecei a tossir depois do Carnaval.', 'logo depois do Carnaval', 'Umas três semanas.', 'três semanas',
     'Ih, já tem um tempo.', 'Depois do Carnaval, deve dar umas três semanas.', 'Foi direto, todo dia.'),
    ('Na quinta da semana passada, voltando do trabalho.', 'na quinta passada', 'Uns nove dias.', 'nove dias',
     'Faz um tempinho, não sei.', 'Na quinta passada, então nove dias.', 'Tem dias que nem tusso.'),
    ('Ontem à noite.', 'ontem à noite', 'Um dia, mais ou menos.', 'um dia', 'Foi agora, recente.',
     'Ontem à noite, então um dia.', 'Desde ontem não parou.'),
    ('No começo do mês.', 'no começo do mês', 'Duas semanas.', 'duas semanas',
     'Já tem um tempo, não sei precisar.', 'No começo do mês, umas duas semanas.',
     'Melhorou no fim de semana, depois voltou.'),
    ('Na volta de uma viagem, no sábado.', 'no sábado, na volta da viagem', 'Cinco dias.', 'cinco dias',
     'Acho que foi depois da viagem, mas não lembro o dia.', 'No sábado da viagem, cinco dias atrás.',
     'Foi todo dia, piorando.'),
    ('No dia do meu aniversário, dia dez.', 'no dia dez', 'Uns doze dias.', 'doze dias',
     'Faz uns dias, não sei quantos.', 'Dia dez, então uns doze dias.', 'Com alguns dias sem tosse.'),
    ('Na terça, quando choveu muito.', 'na terça', 'Três dias.', 'três dias', 'Não sei, faz pouco tempo.',
     'Terça, então três dias.', 'Todos os dias, de manhã e à noite.'),
    ('Numa sexta-feira, quando mudei de casa.', 'na sexta da mudança', 'Dez dias.', 'dez dias',
     'Foi perto da mudança, não sei o dia.', 'Na sexta da mudança, dez dias.',
     'Tem dias melhores e piores, mas não parou.'),
    ('Quando começaram as férias.', 'no começo das férias', 'Quase um mês.', 'quase um mês',
     'Já faz bastante tempo.', 'No começo das férias, quase um mês.', 'Parou uns dias e voltou.'),
    ('Na quarta à tarde, no serviço.', 'na quarta à tarde', 'Dois dias.', 'dois dias', 'Foi esses dias.',
     'Quarta à tarde, dois dias.', 'Desde então, toda hora.'),
    ('Logo depois que pintaram meu quarto.', 'depois da pintura do quarto', 'Uma semana.', 'uma semana',
     'Faz uns dias.', 'Depois da pintura, uma semana.', 'Só piora à noite, mas é todo dia.'),
    ('Numa madrugada fria, no feriado.', 'no feriado', 'Oito dias.', 'oito dias',
     'Já tem uns dias, não lembro.', 'No feriado, oito dias.', 'Teve dois dias de trégua.'),
    ('No primeiro dia de aula.', 'no primeiro dia de aula', 'Onze dias.', 'onze dias',
     'Não lembro bem quando.', 'No primeiro dia de aula, onze dias.', 'Foi constante.'),
    ('Depois de uma gripe, no fim do mês passado.', 'no fim do mês passado', 'Três semanas e pouco.',
     'três semanas', 'Faz tempo já.', 'Fim do mês passado, umas três semanas.', 'Melhora e piora.'),
    ('Sábado de manhã, quando acordei.', 'no sábado de manhã', 'Quatro dias.', 'quatro dias',
     'Foi esses dias aí.', 'Sábado de manhã, quatro dias.', 'Todo dia ao acordar.'),
    ('No dia do jogo, domingo retrasado.', 'no domingo retrasado', 'Treze dias.', 'treze dias',
     'Ah, já tem um tempinho.', 'Domingo retrasado, treze dias.', 'Foi e voltou.'),
    ('Na segunda em que esfriou.', 'na segunda em que esfriou', 'Quinze dias.', 'quinze dias',
     'Não sei dizer.', 'Na segunda que esfriou, quinze dias.', 'Teve uns dias sem tosse.'),
    ('Na sexta passada, depois da academia.', 'na sexta passada', 'Uma semana.', 'uma semana',
     'Faz pouco, não lembro.', 'Sexta passada, uma semana.', 'Todo dia.'),
]

ASSOCIADOS = [
    ('Tive um pouco de febre no começo.', 'a febre', 'A febre foi só nos dois primeiros dias.',
     'A febre veio uns dias depois da tosse.'),
    ('Às vezes sinto um chiado no peito.', 'o chiado', 'O chiado começou faz uns três dias.', 'O chiado veio depois.'),
    ('Meu nariz está escorrendo.', 'o nariz escorrendo', 'Está escorrendo desde ontem.', 'Veio junto com a tosse.'),
    ('Estou com dor de garganta.', 'a dor de garganta', 'A dor de garganta começou antes, na verdade.',
     'A garganta doeu primeiro.'),
    ('Tenho sentido um cansaço.', 'o cansaço', 'O cansaço veio na segunda semana.', 'O cansaço veio depois.'),
    ('Dói um pouco o peito quando tusso forte.', 'a dor no peito', 'A dor no peito apareceu anteontem.',
     'Só depois que a tosse ficou forte.'),
    ('Fiquei rouco também.', 'a rouquidão', 'A rouquidão é de uns quatro dias.', 'Foi junto com a tosse.'),
    ('Às vezes sai um catarro amarelado.', 'o catarro', 'O catarro apareceu no terceiro dia.', 'O catarro veio depois.'),
    ('Tenho espirrado bastante.', 'os espirros', 'Os espirros vêm desde o começo.', 'Vieram juntos.'),
    ('Sinto um pouco de falta de ar quando subo escada.', 'a falta de ar', 'A falta de ar é de uns cinco dias.',
     'Começou depois da tosse.'),
    ('Senti dor de cabeça nos primeiros dias.', 'a dor de cabeça', 'A dor de cabeça durou dois dias.',
     'Foi logo no começo, junto.'),
    ('Meu ouvido ficou meio tampado.', 'o ouvido tampado', 'Isso foi de ontem para hoje.', 'Veio depois da tosse.'),
]

PACIENTE = {
    'associados_negativo': ['Não, só a tosse mesmo.', 'Nada além da tosse.', 'Acho que não, só isso.',
                            'Não reparei em mais nada.', 'Não, nenhum outro sintoma.', 'Só a tosse, mais nada.',
                            'Não que eu tenha percebido.', 'Não, nada disso.'],
    'jargao_resposta': ['Como assim? Não entendi, mas acho que não.', 'Não sei o que é isso.',
                        'Hã? Acho que não tive isso.', 'Não entendi a palavra, mas não.',
                        'Não sei dizer o que é isso.', 'Desculpa, não conheço esse termo.'],
    'historico': [
        ('Tenho pressão alta.', 'Está controlada, tomo remédio certinho.'),
        ('Tenho asma desde criança.', 'Faz tempo que não tenho crise.'),
        ('Sou diabético.', 'Faço acompanhamento a cada três meses.'),
        ('Tenho rinite.', 'Piora no inverno, mas é tranquila.'),
        ('Tive tuberculose há muitos anos.', 'Tratei tudo certinho na época.'),
        ('Tenho problema de tireoide.', 'Controlo com remédio e exame.'),
        ('Tenho refluxo.', 'Às vezes ataca quando como tarde.'),
        ('Já tive pneumonia duas vezes.', 'A última foi há cinco anos, fiquei internado.'),
        ('Tenho bronquite.', 'Faz uns dois anos que não precisei de atendimento.'),
        ('Fiz cirurgia de vesícula.', 'Foi há três anos, sem problema depois.'),
        ('Tenho colesterol alto.', 'Acompanho no posto.'),
        ('Tenho sinusite de vez em quando.', 'Costuma vir no frio.'),
    ],
    'historico_negativo': ['Não tenho nenhum problema de saúde.', 'Não, sou saudável.', 'Nada que eu saiba.',
                           'Nunca tive nada sério.', 'Não faço tratamento de nada.', 'Não, nenhuma doença.',
                           'Só gripes de vez em quando.', 'Não, nunca precisei.'],
    'med_habitual': ['Tomo losartana todo dia.', 'Uso metformina.', 'Tomo um remédio para tireoide de manhã.',
                     'Uso a bombinha quando preciso.', 'Tomo omeprazol.', 'Uso anticoncepcional.',
                     'Tomo sinvastatina.', 'Uso um spray nasal de vez em quando.', 'Tomo remédio para pressão.',
                     'Uso vitamina D.'],
    'med_habitual_negativo': ['Não uso nada de rotina.', 'Nenhum remédio fixo.', 'Não tomo nada todo dia.',
                              'Não, nada contínuo.', 'Não uso remédio nenhum.', 'Nada de uso diário.'],
    'med_recente': ['Tomei um xarope que tinha em casa.', 'Tomei dipirona dois dias.', 'Chupei umas pastilhas.',
                    'Tomei um chá e um antigripal.', 'Usei um xarope de farmácia.', 'Tomei paracetamol.',
                    'Tomei um antialérgico que tinha em casa.', 'Tomei ibuprofeno uma vez.'],
    'med_recente_negativo': ['Não tomei nada para a tosse.', 'Nada, esperei passar.', 'Não, nenhum remédio.',
                             'Não tomei nada ainda.', 'Não quis tomar nada.', 'Nada por enquanto.'],
    'med_espontaneo': ['Ah, e esses dias {}', 'Esqueci de falar: {}', 'Só para contar: {}', 'Ah, também {}',
                       'Uma coisa que não falei: {}', 'E olha, {}'],
    'med_confirma_resposta': ['Tomei só dois dias.', 'Parei ontem.', 'Ainda estou tomando.',
                              'Foi por conta própria.', 'Não lembro o nome, era da farmácia.', 'Uma vez por dia.'],
    'alergia': [
        ('Tenho, a dipirona me deu manchas.', 'Foi dipirona, fiquei com manchas vermelhas no corpo.',
         'Ah, sou alérgico a dipirona, tá?'),
        ('Sim, penicilina.', 'Penicilina, inchou minha boca.', 'Só para avisar, tenho alergia a penicilina.'),
        ('Uma vez um anti-inflamatório me deu coceira.', 'Era ibuprofeno, coçou o corpo todo.',
         'Ibuprofeno me dá coceira, viu.'),
        ('Já tive reação a um antibiótico.', 'Amoxicilina, fiquei com o corpo empolado.',
         'Não posso tomar amoxicilina, me dá alergia.'),
        ('Tenho alergia a sulfa.', 'Sulfa, me deu muita coceira e inchaço.', 'Ah, e tenho alergia a sulfa.'),
        ('Sim, mas não lembro o nome do remédio.', 'Era um antibiótico, fiquei com falta de ar e manchas.',
         'Eu tenho alergia a um antibiótico, só não lembro o nome.'),
        ('Aspirina me faz mal.', 'Aspirina, me deu chiado no peito.', 'Aspirina eu não tomo, me dá alergia.'),
        ('Tive alergia com um remédio para dor.', 'Foi diclofenaco, o rosto inchou.',
         'Remédio para dor tipo diclofenaco me dá alergia.'),
    ],
    'alergia_negativo': ['Não, nenhuma.', 'Que eu saiba, não.', 'Nunca tive.', 'Não tenho alergia a remédio.',
                         'Nunca tive reação.', 'Acho que não.', 'Não, posso tomar de tudo.',
                         'Nenhuma que eu conheça.'],
    'sife': ['Tenho dormido mal e acordo cansado.', 'Fico com medo de ser algo mais sério.',
             'Estou faltando no trabalho por causa disso.', 'Acho que pode ser por causa da poeira.',
             'Queria só saber se é algo grave.', 'Não consigo mais fazer minha caminhada.',
             'Meus colegas ficam incomodados.', 'Fico preocupado de passar para meus netos.',
             'Espero sair daqui com uma orientação.', 'Está atrapalhando minhas aulas.',
             'Tenho vergonha de tossir na rua.', 'Penso que é do cigarro do vizinho.',
             'Ando muito cansado e irritado.', 'Tenho medo de ter que ficar afastado.'],
    'inicio_espontaneo': ['Começou {inicio_curto}.', 'Isso começou {inicio_curto}.', 'Comecei a tossir {inicio_curto}.',
                          'A primeira vez foi {inicio_curto}.', 'Apareceu {inicio_curto}.', 'Notei a tosse {inicio_curto}.'],
    'duracao_espontanea': ['Já faz {duracao_curta} que estou assim.', 'Estou assim há {duracao_curta}.',
                           'Isso já dura {duracao_curta}.', 'Faz {duracao_curta} que não passa.',
                           'Tenho isso há {duracao_curta}.', 'Já tem {duracao_curta} que estou tossindo.'],
    'confirmacao': ['Isso.', 'Isso mesmo.', 'É, foi isso.', 'Exato.', 'Correto.', 'É isso aí.'],
    'agradece': ['Obrigado.', 'Assim está melhor.', 'Obrigada, pode continuar.', 'Tudo certo agora.',
                 'Melhorou, obrigado.', 'Pode seguir.'],
    'encerra_aberto': ['É isso mesmo, não tenho mais nada.', 'Não, acho que é só isso.', 'Está certo, obrigado.',
                       'Não tenho dúvida, obrigado.', 'É isso, só isso mesmo.', 'Não, tudo certo.'],
    'encerra_fechado': ['Tá bom, obrigado.', 'Está certo.', 'Obrigada.', 'Tudo bem.', 'Combinado.', 'Certo.'],
}

# --- Justificativas -----------------------------------------------------------------------------

JUSTIFICATIVAS = {
    ('abertura', 'nivel3'): ['Acolheu a pessoa, apresentou seu papel, explicou o propósito da conversa e abriu espaço para o relato.',
                             'Apresentou-se como estudante, explicou para que servia a conversa e convidou a pessoa a contar o motivo da consulta.'],
    ('abertura', 'nivel2'): ['Acolheu, apresentou seu papel e convidou a pessoa a contar o motivo da consulta.',
                             'Apresentou-se como estudante e abriu espaço para o relato, sem explicar o propósito da conversa.'],
    ('abertura', 'nivel1'): ['Abriu espaço para a pessoa falar, sem apresentar seu papel na entrevista.',
                             'Convidou a pessoa a contar o motivo da consulta, mas não se apresentou.'],
    ('abertura', 'lacuna'): ['Começou com uma pergunta fechada, sem se apresentar nem convidar a pessoa ao relato.',
                             'Não se apresentou nem convidou a pessoa a contar o motivo da consulta.'],
    ('encerramento', 'nivel3'): ['Resumiu a queixa e sua evolução e abriu espaço para correções e dúvidas.',
                                 'Retomou a queixa com início ou duração e convidou a pessoa a corrigir, acrescentar ou perguntar.'],
    ('encerramento', 'nivel2'): ['Resumiu o principal e perguntou se a pessoa queria corrigir ou acrescentar algo.',
                                 'Retomou a queixa principal e ofereceu espaço para completar o relato.'],
    ('encerramento', 'convite'): ['Perguntou se havia algo a acrescentar, sem resumir a história.',
                                  'Ofereceu espaço para completar o relato, mas não fez um resumo.'],
    ('encerramento', 'resumo'): ['Resumiu a queixa, mas não ofereceu espaço para corrigir ou acrescentar.',
                                 'Fez uma síntese breve e encerrou sem perguntar se a pessoa queria completar.'],
    ('encerramento', 'lacuna'): ['Encerrou sem resumir a história nem oferecer espaço para corrigir ou acrescentar algo.',
                                 'Finalizou a conversa sem síntese e sem convidar a pessoa a completar o relato.'],
    ('hda_inicio', 'pergunta'): ['Perguntou quando a tosse começou.', 'Investigou o início da tosse.'],
    ('hda_inicio', 'esclarece'): ['Perguntou quando a tosse começou e esclareceu a referência temporal imprecisa.',
                                  'Diante de uma resposta vaga, ajudou a pessoa a situar o início da tosse.'],
    ('hda_inicio', 'confirma'): ['Confirmou o início da tosse que a pessoa havia relatado.',
                                 'Retomou e confirmou quando a tosse começou.'],
    ('hda_inicio', 'combinado'): ['Na mesma pergunta, investigou quando a tosse começou.',
                                  'Perguntou pelo início da tosse junto com a duração.'],
    ('hda_inicio', 'lacuna'): ['Não perguntou nem confirmou quando a tosse começou.',
                               'Não se observou pergunta sobre o início da tosse.'],
    ('hda_inicio', 'lacuna_espontaneo'): ['A pessoa contou quando a tosse começou, mas o estudante não retomou nem confirmou a informação.'],
    ('hda_inicio', 'lacuna_outro'): ['Perguntou sobre o tempo de outro sintoma, não sobre o início da tosse.'],
    ('hda_duracao', 'pergunta'): ['Perguntou há quanto tempo a tosse está presente.', 'Investigou a duração da tosse.'],
    ('hda_duracao', 'continuidade'): ['Investigou há quanto tempo a tosse está presente e se ela foi contínua ou teve pausas.',
                                      'Perguntou a duração e esclareceu se a tosse teve intervalos.'],
    ('hda_duracao', 'confirma'): ['Confirmou a duração da tosse que a pessoa havia relatado.',
                                  'Retomou e confirmou há quanto tempo a tosse está presente.'],
    ('hda_duracao', 'combinado'): ['Na mesma pergunta, investigou há quanto tempo a tosse está presente.',
                                   'Perguntou pela duração da tosse junto com o início.'],
    ('hda_duracao', 'lacuna'): ['Não perguntou nem confirmou há quanto tempo a tosse está presente.',
                                'Não se observou pergunta sobre a duração da tosse.'],
    ('hda_duracao', 'lacuna_espontaneo'): ['A pessoa contou há quanto tempo tosse, mas o estudante não retomou nem confirmou a informação.'],
    ('hda_duracao', 'lacuna_outro'): ['Perguntou sobre o tempo de outro sintoma, não sobre a duração da tosse.'],
    ('sintomas_associados', 'pergunta'): ['Perguntou sobre outros sintomas além da tosse.',
                                          'Investigou sintomas que acompanharam a tosse.'],
    ('sintomas_associados', 'sequencia'): ['Explorou o sintoma associado relatado e o situou na sequência da tosse.',
                                           'Relacionou o sintoma associado à evolução da tosse.'],
    ('sintomas_associados', 'outro_tempo'): ['Explorou o sintoma associado que a pessoa relatou.'],
    ('sintomas_associados', 'jargao'): ['Perguntou sobre sintomas associados com termos técnicos que a pessoa não compreendeu.'],
    ('sintomas_associados', 'lacuna'): ['Não perguntou sobre sintomas associados à tosse.',
                                        'Não se observou exploração de outros sintomas.'],
    ('antecedentes', 'pergunta'): ['Perguntou sobre condições de saúde anteriores ou em acompanhamento.',
                                   'Investigou os antecedentes de saúde.'],
    ('antecedentes', 'aprofunda'): ['Perguntou sobre condições de saúde e explorou a condição relatada.',
                                    'Investigou os antecedentes e fez uma pergunta de seguimento sobre a condição citada.'],
    ('antecedentes', 'lacuna'): ['Não perguntou sobre condições de saúde anteriores ou em acompanhamento.'],
    ('medicamentos', 'habitual'): ['Perguntou sobre medicamentos de uso habitual.'],
    ('medicamentos', 'recente'): ['Perguntou sobre medicamentos usados desde o início da tosse.'],
    ('medicamentos', 'ambos'): ['Perguntou sobre o uso habitual e o uso recente de medicamentos.',
                                'Investigou tanto os remédios de rotina quanto o que foi tomado para a tosse.'],
    ('medicamentos', 'confirma'): ['Retomou o medicamento que a pessoa mencionou.'],
    ('medicamentos', 'lacuna'): ['Não perguntou sobre medicamentos em uso.',
                                 'Não se observou pergunta sobre medicamentos.'],
    ('medicamentos', 'lacuna_espontaneo'): ['A pessoa mencionou um medicamento, mas o estudante não retomou a informação nem perguntou sobre outros.'],
    ('alergias', 'pergunta'): ['Perguntou sobre alergia ou reação prévia a medicamentos.',
                               'Investigou alergias a medicamentos.'],
    ('alergias', 'aprofunda'): ['Perguntou sobre alergia a medicamentos e explorou qual medicamento e qual reação.',
                                'Diante da alergia relatada, perguntou o medicamento e o tipo de reação.'],
    ('alergias', 'confirma'): ['Confirmou a alergia a medicamento que a pessoa relatou.'],
    ('alergias', 'lacuna'): ['Não perguntou sobre alergias a medicamentos.',
                             'Não se observou pergunta nem confirmação sobre alergias a medicamentos.'],
    ('alergias', 'lacuna_espontaneo'): ['A pessoa relatou alergia a medicamento, mas o estudante não confirmou nem explorou a informação.'],
    ('progressao', 'nivel3'): ['Desenvolveu a queixa antes de mudar de assunto e sinalizou a transição.'],
    ('progressao', 'nivel2'): ['Desenvolveu a queixa principal antes de passar ao contexto de saúde.',
                               'Explorou a tosse antes de mudar de assunto, com uma sequência compreensível.'],
    ('progressao', 'nivel1'): ['Passou aos antecedentes antes de terminar de desenvolver a queixa principal.',
                               'Alternou entre a tosse e outros temas, sem completar a queixa antes de mudar de assunto.'],
    ('progressao', 'lacuna'): ['Não desenvolveu a queixa principal; as perguntas trataram de outros temas.'],
    ('escuta_clareza', 'acolhe'): ['Reconheceu a dificuldade expressa pela pessoa e checou se havia compreendido.'],
    ('escuta_clareza', 'responde'): ['Usou linguagem compreensível e respondeu ao pedido da pessoa.'],
    ('escuta_clareza', 'padrao'): ['Usou linguagem compreensível e retomou o relato da pessoa.',
                                   'Fez perguntas compreensíveis e pertinentes ao que a pessoa contou.'],
    ('escuta_clareza', 'ignora'): ['Seguiu para outra pergunta sem responder ao pedido da pessoa.'],
    ('escuta_clareza', 'jargao'): ['Usou termos técnicos que a pessoa não compreendeu e não reformulou a pergunta.'],
    ('sife', 'um'): ['Explorou uma dimensão da perspectiva da pessoa: impacto, preocupação, ideias ou expectativas.',
                     'Perguntou sobre como a tosse afeta a pessoa.'],
    ('sife', 'dois'): ['Explorou mais de uma dimensão da perspectiva da pessoa.',
                       'Perguntou sobre impacto e preocupações ou expectativas da pessoa.'],
    ('sife', 'lacuna'): ['Não explorou sentimentos, ideias, impacto no cotidiano ou expectativas da pessoa.'],
}
INCONCLUSIVO_RUIDO = 'A fala inaudível impede confirmar se este critério foi abordado.'
INCONCLUSIVO_CORTE = 'A transcrição termina antes do fim da entrevista; não é possível confirmar a omissão.'
CRITERIOS = ('abertura', 'encerramento', 'hda_inicio', 'hda_duracao', 'sintomas_associados', 'antecedentes',
             'medicamentos', 'alergias', 'progressao', 'escuta_clareza', 'sife')


# --- Partição das formulações -------------------------------------------------------------------

def split_pool(name, items):
    """Divide uma lista de formulações de forma determinística e sem interseção entre partições."""
    items = list(items)
    if len(items) < 5:
        raise ValueError(f'O conjunto {name} precisa de pelo menos cinco formulações')
    order = list(range(len(items)))
    random.Random(f'{SEED}:{name}').shuffle(order)
    test = max(1, round(len(items) * FRACOES['teste']))
    valid = max(1, round(len(items) * FRACOES['validacao']))
    parts = {'teste': order[:test], 'validacao': order[test:test + valid], 'treino': order[test + valid:]}
    return {partition: [items[index] for index in sorted(indexes)] for partition, indexes in parts.items()}


def pools():
    sources = {**{f'estudante:{key}': value for key, value in ESTUDANTE.items()},
               **{f'paciente:{key}': value for key, value in PACIENTE.items()},
               'pistas': PISTAS, 'queixas': QUEIXAS, 'tempos': TEMPOS, 'associados': ASSOCIADOS}
    result = {partition: {} for partition in PARTICOES}
    for name, items in sources.items():
        for partition, chosen in split_pool(name, items).items():
            result[partition][name] = chosen
    return result


# --- Construção de um diálogo --------------------------------------------------------------------

def weighted(rng, options):
    total = sum(weight for _, weight in options)
    point = rng.random() * total
    for value, weight in options:
        point -= weight
        if point < 0:
            return value
    return options[-1][0]


def lower_first(text):
    return text[:1].lower() + text[1:]


def persona(pool, rng):
    tempo = rng.choice(pool['tempos'])
    return {
        'queixa': rng.choice(pool['queixas']),
        'tempo': dict(zip(('inicio', 'inicio_curto', 'duracao', 'duracao_curta', 'impreciso', 'combinado',
                           'continuidade'), tempo)),
        'associado': rng.choice(pool['associados']) if rng.random() < 0.65 else None,
        'historico': rng.choice(pool['paciente:historico']) if rng.random() < 0.6 else None,
        'med_habitual': rng.choice(pool['paciente:med_habitual']) if rng.random() < 0.55 else None,
        'med_recente': rng.choice(pool['paciente:med_recente']) if rng.random() < 0.5 else None,
        'alergia': rng.choice(pool['paciente:alergia']) if rng.random() < 0.45 else None,
    }


def plan(person, rng):
    combined = rng.random() < 0.15
    onset = 'combinado' if combined else weighted(rng, [('pergunta', 0.4), ('esclarece', 0.15), ('confirma', 0.1),
                                                         ('espontaneo', 0.1), ('ausente', 0.25)])
    duration = 'combinado' if combined else weighted(rng, [('pergunta', 0.4), ('continuidade', 0.15),
                                                           ('confirma', 0.1), ('espontaneo', 0.1),
                                                           ('ausente', 0.25)])
    if combined and rng.random() < 0.3:
        duration = 'combinado_continuidade'
    associated = weighted(rng, [('ausente', 0.3), ('pergunta', 0.4), ('sequencia', 0.18), ('jargao', 0.12)])
    if associated == 'sequencia' and not person['associado']:
        associated = 'pergunta'
    other_time = bool(person['associado']) and associated in ('pergunta', 'sequencia') and rng.random() < 0.35
    history = weighted(rng, [('ausente', 0.3), ('pergunta', 0.5), ('aprofunda', 0.2)])
    if history == 'aprofunda' and not person['historico']:
        history = 'pergunta'
    meds = weighted(rng, [('ausente', 0.25), ('habitual', 0.2), ('recente', 0.2), ('ambos', 0.2),
                          ('confirma', 0.08), ('espontaneo', 0.07)])
    if meds in ('confirma', 'espontaneo') and not person['med_recente']:
        meds = 'recente'
    allergy = weighted(rng, [('ausente', 0.3), ('pergunta', 0.35), ('aprofunda', 0.15), ('confirma', 0.1),
                             ('espontaneo', 0.1)])
    if allergy in ('aprofunda', 'confirma', 'espontaneo') and not person['alergia']:
        allergy = 'pergunta'
    return {
        'abertura': weighted(rng, [(3, 0.25), (2, 0.3), (1, 0.3), (0, 0.15)]),
        'inicio': onset, 'duracao': duration, 'associados': associated, 'outro_tempo': other_time,
        'antecedentes': history, 'medicamentos': meds, 'alergias': allergy,
        'sife': weighted(rng, [('ausente', 0.35), ('um', 0.45), ('dois', 0.2)]),
        'sife_no_fim': rng.random() < 0.4,
        'ordem': weighted(rng, [('normal', 0.7), ('historia_primeiro', 0.15), ('intercalado', 0.15)]),
        'transicao': rng.random() < 0.35,
        'pista': weighted(rng, [(None, 0.55), ('ignora', 0.15), ('responde', 0.15), ('acolhe', 0.15)]),
        'administrativo': rng.random() < 0.35,
        'encerramento': weighted(rng, [(3, 0.2), (2, 0.2), ('convite', 0.15), ('resumo', 0.15), (0, 0.3)]),
        'ruido': rng.random() < 0.1,
        'corte': weighted(rng, [(None, 0.92), ('sem_encerramento', 0.05), ('sem_historia', 0.03)]),
    }


def turn(speaker, text, *events, tags=()):
    return {'speaker': speaker, 'text': text, 'events': list(events), 'tags': set(tags)}


def ev(criterion, level, key):
    return (criterion, level, key)


def hda_segments(person, choice, pool, rng):
    """Segmentos da história da doença atual: tempo, sintomas associados e perspectiva."""
    pick = lambda name: rng.choice(pool[f'estudante:{name}'])
    patient = lambda name: rng.choice(pool[f'paciente:{name}'])
    tempo = person['tempo']
    segments = []
    if choice['inicio'] == 'combinado':
        events = [ev('hda_inicio', 2, 'combinado'), ev('hda_duracao', 2, 'combinado')]
        segment = [turn('student', pick('inicio_duracao'), *events, tags={'hda'}),
                   turn('patient', tempo['combinado'])]
        if choice['duracao'] == 'combinado_continuidade':
            segment += [turn('student', pick('duracao_continuidade'), ev('hda_duracao', 3, 'continuidade'),
                             tags={'hda'}), turn('patient', tempo['continuidade'])]
        segments.append(segment)
    else:
        if choice['inicio'] == 'pergunta':
            segments.append([turn('student', pick('inicio_pergunta'), ev('hda_inicio', 2, 'pergunta'), tags={'hda'}),
                             turn('patient', tempo['inicio'])])
        elif choice['inicio'] == 'esclarece':
            segments.append([turn('student', pick('inicio_pergunta'), ev('hda_inicio', 2, 'pergunta'), tags={'hda'}),
                             turn('patient', tempo['impreciso']),
                             turn('student', pick('inicio_esclarece'), ev('hda_inicio', 3, 'esclarece'), tags={'hda'}),
                             turn('patient', tempo['inicio'])])
        elif choice['inicio'] == 'confirma':
            segments.append([turn('student', pick('inicio_confirma').format(**tempo), ev('hda_inicio', 2, 'confirma'),
                                  tags={'hda'}), turn('patient', patient('confirmacao'))])
        if choice['duracao'] == 'pergunta':
            segments.append([turn('student', pick('duracao_pergunta'), ev('hda_duracao', 2, 'pergunta'), tags={'hda'}),
                             turn('patient', tempo['duracao'])])
        elif choice['duracao'] == 'continuidade':
            segments.append([turn('student', pick('duracao_pergunta'), ev('hda_duracao', 2, 'pergunta'), tags={'hda'}),
                             turn('patient', tempo['duracao']),
                             turn('student', pick('duracao_continuidade'), ev('hda_duracao', 3, 'continuidade'),
                                  tags={'hda'}),
                             turn('patient', tempo['continuidade'])])
        elif choice['duracao'] == 'confirma':
            segments.append([turn('student', pick('duracao_confirma').format(**tempo),
                                  ev('hda_duracao', 2, 'confirma'), tags={'hda'}),
                             turn('patient', patient('confirmacao'))])
    associated = person['associado']
    if choice['associados'] in ('pergunta', 'sequencia'):
        answer = associated[0] if associated else patient('associados_negativo')
        segment = [turn('student', pick('associados_pergunta'), ev('sintomas_associados', 2, 'pergunta'), tags={'hda'}),
                   turn('patient', answer)]
        if choice['associados'] == 'sequencia':
            segment += [turn('student', pick('associados_sequencia').format(sintoma=associated[1]),
                             ev('sintomas_associados', 3, 'sequencia'), tags={'hda'}),
                        turn('patient', associated[3])]
        if choice['outro_tempo']:
            segment += [turn('student', pick('outro_tempo').format(sintoma=associated[1]),
                             ev('sintomas_associados', 2, 'outro_tempo'), tags={'hda', 'outro_tempo'}),
                        turn('patient', associated[2])]
        segments.append(segment)
    elif choice['associados'] == 'jargao':
        segments.append([turn('student', pick('jargao'), ev('sintomas_associados', 1, 'jargao'),
                              tags={'hda', 'jargao'}), turn('patient', patient('jargao_resposta'))])
    rng.shuffle(segments)
    return segments


def sife_segment(person, choice, pool, rng):
    if choice['sife'] == 'ausente':
        return None
    answers = rng.sample(pool['paciente:sife'], 2)
    if choice['sife'] == 'um':
        return [turn('student', rng.choice(pool['estudante:sife_um']), ev('sife', 2, 'um')),
                turn('patient', answers[0])]
    return [turn('student', rng.choice(pool['estudante:sife_dois']), ev('sife', 3, 'dois')),
            turn('patient', ' '.join(answers))]


def history_segments(person, choice, pool, rng):
    pick = lambda name: rng.choice(pool[f'estudante:{name}'])
    patient = lambda name: rng.choice(pool[f'paciente:{name}'])
    segments = []
    history = person['historico']
    if choice['antecedentes'] != 'ausente':
        segment = [turn('student', pick('antecedentes_pergunta'), ev('antecedentes', 2, 'pergunta'), tags={'hist'}),
                   turn('patient', history[0] if history else patient('historico_negativo'))]
        if choice['antecedentes'] == 'aprofunda':
            segment += [turn('student', pick('antecedentes_aprofunda'), ev('antecedentes', 3, 'aprofunda'),
                             tags={'hist'}), turn('patient', history[1])]
        segments.append(segment)
    usual = person['med_habitual'] or patient('med_habitual_negativo')
    recent = person['med_recente'] or patient('med_recente_negativo')
    meds = choice['medicamentos']
    if meds == 'habitual':
        segments.append([turn('student', pick('medicamentos_habitual'), ev('medicamentos', 2, 'habitual'),
                              tags={'hist'}), turn('patient', usual)])
    elif meds == 'recente':
        segments.append([turn('student', pick('medicamentos_recente'), ev('medicamentos', 2, 'recente'),
                              tags={'hist'}), turn('patient', recent)])
    elif meds == 'ambos':
        segments.append([turn('student', pick('medicamentos_ambos'), ev('medicamentos', 3, 'ambos'),
                              tags={'hist'}), turn('patient', f'{usual} {recent}')])
    allergy = person['alergia']
    if choice['alergias'] in ('pergunta', 'aprofunda'):
        segment = [turn('student', pick('alergia_pergunta'), ev('alergias', 2, 'pergunta'), tags={'hist'}),
                   turn('patient', allergy[0] if allergy else patient('alergia_negativo'))]
        if choice['alergias'] == 'aprofunda':
            segment += [turn('student', pick('alergia_aprofunda'), ev('alergias', 3, 'aprofunda'), tags={'hist'}),
                        turn('patient', allergy[1])]
        segments.append(segment)
    rng.shuffle(segments)
    return segments


def spontaneous(person, choice, pool, rng):
    """Informações que a pessoa traz sem pergunta e as retomadas que o estudante faz delas."""
    patient = lambda name: rng.choice(pool[f'paciente:{name}'])
    extras, confirmations = [], []
    tempo = person['tempo']
    if choice['inicio'] in ('confirma', 'espontaneo'):
        extras.append(patient('inicio_espontaneo').format(**tempo))
    if choice['duracao'] in ('confirma', 'espontaneo'):
        extras.append(patient('duracao_espontanea').format(**tempo))
    if choice['medicamentos'] in ('confirma', 'espontaneo'):
        extras.append(patient('med_espontaneo').format(lower_first(person['med_recente'])))
        if choice['medicamentos'] == 'confirma':
            confirmations.append([turn('student', rng.choice(pool['estudante:medicamentos_confirma']),
                                       ev('medicamentos', 2, 'confirma'), tags={'hist'}),
                                  turn('patient', patient('med_confirma_resposta'))])
    if choice['alergias'] in ('confirma', 'espontaneo'):
        extras.append(person['alergia'][2])
        if choice['alergias'] == 'confirma':
            confirmations.append([turn('student', rng.choice(pool['estudante:alergia_confirma']),
                                       ev('alergias', 2, 'confirma'), tags={'hist'}),
                                  turn('patient', patient('confirmacao'))])
    return extras, confirmations


def opening(person, level, pool, rng, extras):
    complaint = ' '.join([person['queixa'][0], *extras])
    if level == 0:
        question, answer = rng.choice(pool['estudante:abertura_0'])
        return [turn('student', question), turn('patient', f'{answer} {complaint}')]
    text = rng.choice(pool[f'estudante:abertura_{level}'])
    return [turn('student', text, ev('abertura', level, f'nivel{level}')), turn('patient', complaint)]


def arrange(hda, history, choice, pool, rng):
    """Ordena os blocos e marca as transições que definem a progressão."""
    if not history or not hda:
        return hda + history
    if choice['ordem'] == 'historia_primeiro':
        return history + hda
    if choice['ordem'] == 'intercalado' and len(hda) > 1:
        cut = rng.randrange(1, len(hda))
        return hda[:cut] + history[:1] + hda[cut:] + history[1:]
    if choice['transicao']:
        first = history[0][0]
        history = [[dict(first, text=f"{rng.choice(pool['estudante:transicao'])} {first['text']}",
                         tags=first['tags'] | {'transicao'})] + history[0][1:]] + history[1:]
    return hda + history


def closing(person, level, pool, rng, obtained):
    queixa = person['queixa'][1]
    if level == 3 and not obtained:
        level = 2
    if level == 3:
        tempo = person['tempo']
        parts = []
        if 'inicio' in obtained:
            parts.append(f"começou {tempo['inicio_curto']}")
        if 'duracao' in obtained:
            parts.append(f"está presente há {tempo['duracao_curta']}" if not parts
                         else f"já dura {tempo['duracao_curta']}")
        text = rng.choice(pool['estudante:encerramento_3']).format(queixa=queixa, evolucao=' e '.join(parts))
        answer = 'paciente:encerra_aberto'
    elif level in (2, 'resumo'):
        name = 'encerramento_2' if level == 2 else 'encerramento_1b'
        text = rng.choice(pool[f'estudante:{name}']).format(queixa=queixa)
        answer = 'paciente:encerra_aberto' if level == 2 else 'paciente:encerra_fechado'
    elif level == 'convite':
        text, answer = rng.choice(pool['estudante:encerramento_1a']), 'paciente:encerra_aberto'
    else:
        text, answer = rng.choice(pool['estudante:encerramento_0']), 'paciente:encerra_fechado'
    events = () if level == 0 else (ev('encerramento', {'convite': 1, 'resumo': 1}.get(level, level),
                                       {3: 'nivel3', 2: 'nivel2'}.get(level, level)),)
    return [turn('student', text, *events, tags={'encerramento'}), turn('patient', rng.choice(pool[answer]))]


def insert_cue(segments, choice, pool, rng):
    """Acrescenta uma dificuldade da pessoa ao fim de um segmento e a reação do estudante a ela."""
    if not choice['pista'] or len(segments) < 2:
        return segments
    cue, simple, careful = rng.choice(pool['pistas'])
    index = rng.randrange(0, len(segments) - 1)
    segment = [dict(item) for item in segments[index]]
    segment[-1]['text'] = f"{segment[-1]['text']} {cue}"
    segment[-1]['tags'] = segment[-1]['tags'] | {'pista'}
    if choice['pista'] == 'responde':
        segment += [turn('student', simple, tags={'resposta_pista'}),
                    turn('patient', rng.choice(pool['paciente:agradece']))]
    elif choice['pista'] == 'acolhe':
        segment += [turn('student', careful, tags={'acolhe_pista'}),
                    turn('patient', rng.choice(pool['paciente:agradece']))]
    else:
        following = [dict(item) for item in segments[index + 1]]
        following[0]['tags'] = following[0]['tags'] | {'ignora_pista'}
        segments = segments[:index + 1] + [following] + segments[index + 2:]
    return segments[:index] + [segment] + segments[index + 1:]


def neutral_ack(segments, choice, pool, rng):
    """Depois de uma informação espontânea não retomada, o estudante segue com um reconhecimento neutro."""
    if not segments or not any(choice[key] == 'espontaneo' for key in ('inicio', 'duracao', 'medicamentos', 'alergias')):
        return segments
    if rng.random() < 0.5:
        first = dict(segments[0][0])
        first['text'] = f"{rng.choice(pool['estudante:ack'])} {first['text']}"
        segments = [[first] + segments[0][1:]] + segments[1:]
    return segments


def build_turns(person, choice, pool, rng):
    extras, confirmations = spontaneous(person, choice, pool, rng)
    hda = hda_segments(person, choice, pool, rng)
    hda_confirms = [segment for segment in hda if any(
        key in ('confirma',) for _, _, key in segment[0]['events'])]
    hda = [segment for segment in hda if segment not in hda_confirms]
    history = history_segments(person, choice, pool, rng)
    hda = hda_confirms + hda
    history = confirmations + history
    middle = arrange(hda, history, choice, pool, rng)
    sife = sife_segment(person, choice, pool, rng)
    if sife:
        if choice['sife_no_fim'] or not hda:
            middle = middle + [sife]
        else:
            middle = middle[:len(hda)] + [sife] + middle[len(hda):] if choice['ordem'] == 'normal' \
                else [sife] + middle
    if choice['administrativo']:
        question, answer = rng.choice(pool['estudante:administrativo'])
        middle.insert(rng.randrange(0, len(middle) + 1), [turn('student', question, tags={'administrativo'}),
                                                          turn('patient', answer)])
    middle = neutral_ack(middle, choice, pool, rng)
    if choice['corte'] == 'sem_historia':
        middle = [segment for segment in middle if not any('hist' in item['tags'] for item in segment)]
    segments = [opening(person, choice['abertura'], pool, rng, extras)] + middle
    segments = segments[:1] + insert_cue(segments[1:], choice, pool, rng) if len(segments) > 2 else segments
    turns = [item for segment in segments for item in segment]
    if choice['ruido']:
        candidates = [index for index, item in enumerate(turns) if item['speaker'] == 'student' and index > 0
                      and item['tags'] & {'hda', 'hist'}
                      and not item['tags'] & {'transicao', 'ignora_pista', 'jargao'}]
        if candidates:
            index = rng.choice(candidates)
            turns[index] = {'speaker': 'student', 'text': INAUDIVEL, 'events': [], 'tags': {'ruido'},
                            'qualidade': 'inaudivel'}
    if choice['corte'] is None:
        obtained = {name for item in turns for criterion, level, _ in item['events']
                    for name, key in (('inicio', 'hda_inicio'), ('duracao', 'hda_duracao'))
                    if criterion == key and level >= 2}
        turns += closing(person, choice['encerramento'], pool, rng, obtained)
    for index, item in enumerate(turns, start=1):
        item['id'] = str(index)
    return turns


# --- Referência por construção ------------------------------------------------------------------

def window(turns, item):
    if item.get('janela') == 'abertura':
        return turns[:3]
    if item.get('janela') == 'encerramento':
        return turns[-3:]
    return turns


def finding(level, ids, justification):
    state = {None: 'inconclusivo', 0: 'ausente', 1: 'parcial', 2: 'abordado', 3: 'abordado'}[level]
    return {'estado': state, 'nivel': level, 'falas': sorted(set(ids), key=int), 'justificativa': justification}


def absence(turns, item, complete, justification):
    scope = window(turns, item)
    noisy = [entry['id'] for entry in scope if entry.get('qualidade', 'ok') != 'ok']
    if complete and not noisy:
        return finding(0, [], justification)
    return finding(None, noisy, INCONCLUSIVO_RUIDO if noisy else INCONCLUSIVO_CORTE)


def reference(turns, choice, rubric, complete, rng):
    items = {item['id']: item for item in rubric['criterios']}
    say = lambda criterion, key: rng.choice(JUSTIFICATIVAS[criterion, key])
    events = defaultdict(list)
    for item in turns:
        for criterion, level, key in item['events']:
            events[criterion].append((level, key, item['id']))
    result = {}
    for criterion in ('abertura', 'encerramento', 'hda_inicio', 'hda_duracao', 'sintomas_associados',
                      'antecedentes', 'medicamentos', 'alergias', 'sife'):
        rows = events.get(criterion)
        if rows:
            best = max(level for level, _, _ in rows)
            key = next(key for level, key, _ in rows if level == best)
            ids = [ref for level, _, ref in rows if level == best]
            if best == 3:
                ids += [ref for level, _, ref in rows if level == 2][:1]
            result[criterion] = finding(best, ids, say(criterion, key))
            continue
        gap = 'lacuna'
        if criterion in ('hda_inicio', 'hda_duracao'):
            mode = choice['inicio' if criterion == 'hda_inicio' else 'duracao']
            if mode == 'espontaneo':
                gap = 'lacuna_espontaneo'
            elif any('outro_tempo' in item['tags'] for item in turns):
                gap = 'lacuna_outro'
        elif criterion in ('medicamentos', 'alergias') and choice[criterion] == 'espontaneo':
            gap = 'lacuna_espontaneo'
        result[criterion] = absence(turns, items[criterion], complete, say(criterion, gap))

    usable = [item for item in turns if item['speaker'] == 'student' and item.get('qualidade', 'ok') == 'ok']
    hda = [int(item['id']) for item in usable if 'hda' in item['tags']]
    history = [int(item['id']) for item in usable if 'hist' in item['tags']]
    transition = [int(item['id']) for item in usable if 'transicao' in item['tags']]
    if not hda:
        result['progressao'] = absence(turns, items['progressao'], complete, say('progressao', 'lacuna'))
    elif history and (min(history) < min(hda) or max(hda) > min(history)):
        result['progressao'] = finding(1, [str(min(hda)), str(min(history))], say('progressao', 'nivel1'))
    elif history and transition:
        result['progressao'] = finding(3, [str(min(hda)), str(transition[0])], say('progressao', 'nivel3'))
    else:
        result['progressao'] = finding(2, [str(min(hda))] + ([str(min(history))] if history else []),
                                       say('progressao', 'nivel2'))

    tagged = lambda tag: [item['id'] for item in usable if tag in item['tags']]
    if tagged('ignora_pista'):
        result['escuta_clareza'] = finding(1, tagged('ignora_pista')[:1], say('escuta_clareza', 'ignora'))
    elif tagged('jargao'):
        result['escuta_clareza'] = finding(1, tagged('jargao')[:1], say('escuta_clareza', 'jargao'))
    elif tagged('acolhe_pista'):
        result['escuta_clareza'] = finding(3, tagged('acolhe_pista'), say('escuta_clareza', 'acolhe'))
    elif tagged('resposta_pista'):
        result['escuta_clareza'] = finding(2, tagged('resposta_pista'), say('escuta_clareza', 'responde'))
    else:
        first = next((item['id'] for item in usable[1:]
                      if item['tags'] & {'hda', 'hist'}), usable[0]['id'])
        result['escuta_clareza'] = finding(2, [first], say('escuta_clareza', 'padrao'))
    return {key: result[key] for key in items}


# --- Conjunto completo ---------------------------------------------------------------------------

def generate(families=None, variants=4, seed=SEED):
    families = families or {'treino': 40, 'validacao': 10, 'teste': 10}
    rubric = feedback.read_json(RUBRICA)
    partitions = pools()
    total = sum(families.values()) * variants
    serial = list(range(1, total + 1))
    random.Random(f'{seed}:ids').shuffle(serial)
    serial = iter(serial)
    cases, references = [], {}
    for partition in PARTICOES:
        pool = partitions[partition]
        for family in range(1, families[partition] + 1):
            person = persona(pool, random.Random(f'{seed}:{partition}:{family}'))
            for variant in range(variants):
                rng = random.Random(f'{seed}:{partition}:{family}:{variant}')
                choice = plan(person, rng)
                turns = build_turns(person, choice, pool, rng)
                complete = choice['corte'] is None
                identifier = f'FB{next(serial):03}'
                references[identifier] = reference(turns, choice, rubric, complete, rng)
                cases.append({
                    'dialogue_id': identifier, 'familia': f'v2-{partition}-{family:02}', 'particao': partition,
                    'transcricao_completa': complete,
                    'turns': [{key: item[key] for key in ('id', 'speaker', 'text', 'qualidade') if key in item}
                              for item in turns],
                    'plano': {key: value for key, value in choice.items()},
                })
    cases.sort(key=lambda case: case['dialogue_id'])
    return cases, references


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def statistics(cases, references):
    by_partition = defaultdict(lambda: {'dialogos': 0, 'falas_estudante': set(), 'falas_paciente': set(),
                                        'rotulos': defaultdict(Counter), 'incompletas': 0, 'ruido': 0,
                                        'turnos': []})
    for case in cases:
        row = by_partition[case['particao']]
        row['dialogos'] += 1
        row['incompletas'] += not case['transcricao_completa']
        row['ruido'] += any(item.get('qualidade') for item in case['turns'])
        row['turnos'].append(len(case['turns']))
        for item in case['turns']:
            if item.get('qualidade'):
                continue
            row['falas_estudante' if item['speaker'] == 'student' else 'falas_paciente'].add(normalized(item['text']))
        for key, value in references[case['dialogue_id']].items():
            row['rotulos'][key][f"{value['estado']}:{value['nivel']}"] += 1
    student = {name: row['falas_estudante'] for name, row in by_partition.items()}
    overlap = {f'{a}∩{b}': len(student[a] & student[b])
               for i, a in enumerate(PARTICOES) for b in PARTICOES[i + 1:] if a in student and b in student}
    return {
        'particoes': {name: {
            'dialogos': row['dialogos'], 'transcricoes_incompletas': row['incompletas'],
            'dialogos_com_ruido': row['ruido'], 'falas_unicas_estudante': len(row['falas_estudante']),
            'falas_unicas_paciente': len(row['falas_paciente']),
            'turnos_min_mediana_max': [min(row['turnos']), sorted(row['turnos'])[len(row['turnos']) // 2],
                                       max(row['turnos'])],
            'rotulos': {key: dict(sorted(value.items())) for key, value in sorted(row['rotulos'].items())},
        } for name, row in by_partition.items()},
        'falas_estudante_compartilhadas': overlap,
    }


def validate(cases, references):
    rubric = feedback.read_json(RUBRICA)
    roteiro = feedback.read_json(ROTEIRO)
    feedback_experiment.verify_groups(cases)
    for partition in PARTICOES:
        packet = feedback_review.public_packet(cases, partition, rubric, roteiro)
        feedback_review.validate_labels(packet, {case['dialogue_id']: references[case['dialogue_id']]
                                                 for case in packet['dialogos']})


def write(output, cases, references):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'referencias-assistidas').mkdir()
    shutil.copyfile(ROTEIRO, output / 'roteiro.json')
    shutil.copyfile(RUBRICA, output / 'rubrica.json')
    public = [{key: case[key] for key in ('dialogue_id', 'familia', 'particao', 'transcricao_completa', 'turns')}
              for case in cases]
    feedback_experiment.dump_new(output / 'casos.json', public)
    feedback_experiment.dump_new(output / 'planos.json', {case['dialogue_id']: case['plano'] for case in cases})
    source = sha256(output / 'casos.json')
    for identifier, findings in sorted(references.items()):
        feedback_experiment.dump_new(output / 'referencias-assistidas' / f'{identifier}.json', {
            'origem': ORIGEM, 'revisores': [], 'revisao_humana_independente': False,
            'avaliacao': findings, 'fonte_sha256': source,
        })
    feedback_experiment.dump_new(output / 'estatisticas.json', {
        'gerador_sha256': sha256(Path(__file__)), 'semente': SEED, 'casos_sha256': source,
        'origem_referencias': ORIGEM, **statistics(cases, references),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--saida', type=Path, required=True)
    parser.add_argument('--familias', type=int, nargs=3, default=(40, 10, 10),
                        metavar=('TREINO', 'VALIDACAO', 'TESTE'))
    parser.add_argument('--variantes', type=int, default=4)
    args = parser.parse_args(argv)
    cases, references = generate(dict(zip(PARTICOES, args.familias)), args.variantes)
    validate(cases, references)
    write(args.saida, cases, references)
    stats = statistics(cases, references)
    print(json.dumps({name: {key: row[key] for key in ('dialogos', 'falas_unicas_estudante')}
                      for name, row in stats['particoes'].items()}, ensure_ascii=False),
          json.dumps(stats['falas_estudante_compartilhadas'], ensure_ascii=False))


if __name__ == '__main__':
    main()
