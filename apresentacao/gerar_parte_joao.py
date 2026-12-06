"""Gera apresentacao/parte_joao.pptx (avaliação e inferência) a partir de resultados/.

Mesmo visual da parte do Gustavo (16:9, Arial, texto 223A38, cartões EEF3F2).
Rodar depois de `python -m src.avaliacao` e de gerar o exemplo de inferência:
    python -m src.inferencia fotos/imagem_teste.jpeg --nao-mostrar --saida resultados/inferencia/imagem_teste.png
    python apresentacao/gerar_parte_joao.py [--exemplo resultados/inferencia/minha_foto.png]
"""
import argparse
import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

from gerar_parte_gustavo import CARTAO, DESTAQUE, ESQ, LARG, SUAVE, TEXTO, br, cabecalho, cartao, texto

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / 'resultados'
BRANCO = TEXTO.__class__(0xFF, 0xFF, 0xFF)


def milhar(n):
    return f'{n:,}'.replace(',', '.')


def pct(v, casas=2):
    return f'{br(v * 100, casas)}%'


def slide_acuracia(prs, m):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    a, b = m['modelos']['28'], m['modelos']['56']
    c = m['comparacao']
    melhor = 'com' if c['diferenca_pp'] > 0 else 'sem'
    cabecalho(s, f'Teste: {pct(a["acuracia_teste"])} sem e {pct(b["acuracia_teste"])} com upscaling',
              f'Mesmas {milhar(m["n_teste"])} imagens do teste oficial, nunca usadas no treino nem na escolha dos pesos')
    w, gap, y = 3.83, 0.35, 1.85
    cartoes = [
        (pct(a['acuracia_teste']), 'sem upscaling (28×28)', f'IC 95%: {pct(a["ic95"][0], 1)} a {pct(a["ic95"][1], 1)}', TEXTO),
        (pct(b['acuracia_teste']), 'com upscaling bicúbico (56×56)', f'IC 95%: {pct(b["ic95"][0], 1)} a {pct(b["ic95"][1], 1)}', DESTAQUE),
        (f'{"+" if c["diferenca_pp"] >= 0 else "−"}{br(abs(c["diferenca_pp"]))} p.p.', 'diferença (56 − 28)', f'McNemar: p = {br(c["p_valor_mcnemar"], 2)}', TEXTO),
    ]
    for i, (valor, rotulo, detalhe, cor) in enumerate(cartoes):
        x = ESQ + i * (w + gap)
        cartao(s, x, y, w, 1.75)
        texto(s, x + 0.25, y + 0.12, w - 0.5, 1.5, [(valor, {'tam': 36, 'negrito': True, 'cor': cor, 'depois': 0}),
                                                   (rotulo, {'tam': 15, 'cor': SUAVE, 'depois': 2}),
                                                   (detalhe, {'tam': 14, 'cor': SUAVE})], meio=True)
    # Tabela de concordância entre os modelos.
    linhas = [('', 'Imagens'), ('Os dois acertam', c['ambos_acertam']), ('Só o 28×28 acerta', c['so_28_acerta']),
              ('Só o 56×56 acerta', c['so_56_acerta']), ('Os dois erram', c['ambos_erram'])]
    tabela = s.shapes.add_table(len(linhas), 2, Inches(ESQ), Inches(4.0), Inches(5.6), Inches(2.6)).table
    tabela.columns[0].width, tabela.columns[1].width = Inches(3.8), Inches(1.8)
    for i, (rotulo, valor) in enumerate(linhas):
        for j, conteudo in enumerate((rotulo, milhar(valor) if isinstance(valor, int) else valor)):
            celula = tabela.cell(i, j)
            celula.text = conteudo
            celula.fill.solid()
            celula.fill.fore_color.rgb = DESTAQUE if i == 0 else CARTAO
            p = celula.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT
            for r in p.runs:
                r.font.name, r.font.size, r.font.bold = 'Arial', Pt(16), i == 0
                r.font.color.rgb = BRANCO if i == 0 else TEXTO
    texto(s, 6.6, 4.0, ESQ + LARG - 6.6, 2.9, [
        ('Como comparar dois modelos no mesmo teste', {'tam': 18, 'negrito': True, 'depois': 8}),
        (f'Só contam as {c["so_28_acerta"] + c["so_56_acerta"]} imagens em que eles discordam.', {'tam': 16}),
        ('Se fossem iguais, cada discordância cairia para um lado com chance de 50%.', {'tam': 16}),
        (f'p = {br(c["p_valor_mcnemar"], 2)}: ' + ('diferença significativa a 5%.' if c['p_valor_mcnemar'] < 0.05
                                                    else 'não há evidência de diferença a 5%.'),
         {'tam': 16, 'negrito': True, 'cor': DESTAQUE}),
    ])
    s.notes_slide.notes_text_frame.text = (
        f'Agora o conjunto de teste oficial, as {m["n_teste"]} imagens que ficaram guardadas até aqui. '
        f'Sem upscaling a CNN acerta {pct(a["acuracia_teste"])}; com a imagem ampliada para 56, {pct(b["acuracia_teste"])}. '
        f'As duas passam com folga dos 80% pedidos no enunciado. A diferença é de {br(abs(c["diferenca_pp"]))} ponto, '
        f'com o modelo {melhor} upscaling à frente. Para saber se isso é real usamos o teste de McNemar, '
        'que compara os dois modelos nas mesmas imagens: só importam as imagens em que um acerta e o outro erra. '
        f'Foram {c["so_28_acerta"]} contra {c["so_56_acerta"]}, e o p-valor de {br(c["p_valor_mcnemar"], 2)} '
        + ('indica diferença significativa.' if c['p_valor_mcnemar'] < 0.05 else
           'mostra que essa diferença é compatível com o acaso: os modelos empatam.')
        + f' Eles dão a mesma resposta em {pct(c["mesma_previsao"], 1)} das imagens.')


def slide_matrizes(prs, m):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    conf = m['modelos']['28']['principais_confusoes']
    cabecalho(s, 'Onde as duas CNNs erram', 'Os erros se concentram nas peças de parte de cima: camisa, camiseta, pulôver e casaco')
    s.shapes.add_picture(str(RES / 'figuras' / 'matrizes_confusao.png'), Inches(ESQ), Inches(1.75),
                         height=Inches(4.75)).name = 'Matrizes de confusão'
    texto(s, ESQ, 6.6, LARG, 0.7, 'Principais confusões (28×28): ' + ' · '.join(
        f'{c["real"]} → {c["previsto"]} ({c["quantidade"]})' for c in conf[:3]), tam=16, cor=SUAVE)
    s.notes_slide.notes_text_frame.text = (
        'Nas matrizes de confusão cada linha é a classe real e cada coluna a prevista; a diagonal são os acertos. '
        'As duas matrizes são quase iguais, ou seja, o upscaling não mudou o tipo de erro. '
        f'A maior confusão é {conf[0]["real"]} classificada como {conf[0]["previsto"]}, {conf[0]["quantidade"]} vezes. '
        'Calçados, bolsas e calças quase não erram, porque têm silhuetas únicas. As peças de parte de cima têm '
        'formato parecido em 28 por 28 e se diferenciam por detalhes como gola, botões e textura, que a resolução '
        'baixa não preserva, e que a bicúbica não consegue recriar.')


def slide_classes(prs, m):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    with open(RES / 'avaliacao' / 'metricas_por_classe.csv', encoding='utf-8') as f:
        classes = list(csv.DictReader(f))
    pior = min(classes, key=lambda c: float(c['revocacao_28']) + float(c['revocacao_56']))
    cabecalho(s, 'Acurácia por classe e erros mais confiantes',
              f'{pior["classe"]} é a classe mais difícil: {pct(float(pior["revocacao_28"]), 1)} e '
              f'{pct(float(pior["revocacao_56"]), 1)} de acerto')
    s.shapes.add_picture(str(RES / 'figuras' / 'acuracia_por_classe.png'), Inches(ESQ), Inches(1.75),
                         width=Inches(6.3)).name = 'Acurácia por classe'
    s.shapes.add_picture(str(RES / 'figuras' / 'exemplos_erros.png'), Inches(7.1), Inches(1.75),
                         width=Inches(ESQ + LARG - 7.1)).name = 'Erros mais confiantes'
    a, b = m['modelos']['28'], m['modelos']['56']
    texto(s, ESQ, 6.0, LARG, 1.3, [
        f'F1 macro: {br(a["f1_macro"], 3)} sem upscaling e {br(b["f1_macro"], 3)} com upscaling.',
        'Os erros com maior confiança incluem rótulos discutíveis da própria base (peças entre duas classes).',
    ], tam=16)
    s.notes_slide.notes_text_frame.text = (
        'Aqui a acurácia de cada classe, que é a revocação: de todas as camisas, quantas o modelo achou. '
        f'{pior["classe"]} fica bem abaixo das outras nos dois modelos. À direita estão os erros em que o modelo estava mais '
        'confiante. Vários deles são peças que até uma pessoa classificaria diferente do rótulo, o que mostra '
        'um limite da própria base.')


def slide_inferencia(prs, m, exemplo):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, 'Inferência com qualquer imagem', 'A foto é levada ao formato do Fashion-MNIST antes de entrar na CNN')
    etapas = [('Cinza', 'BGR → tons de cinza'), ('Inversão', 'se a borda é clara'), ('Otsu + morfologia', 'máscara da peça'),
              ('Recorte', 'centralizado em quadrado'), ('28×28', 'INTER_AREA'), ('CNN', '28×28 e 56×56')]
    w, gap, y = 1.78, 0.3, 1.75
    for i, (nome, det) in enumerate(etapas):
        x = ESQ + i * (w + gap)
        ultimo = i == len(etapas) - 1
        cartao(s, x, y, w, 1.0, DESTAQUE if ultimo else CARTAO)
        cor = BRANCO if ultimo else TEXTO
        texto(s, x + 0.08, y + 0.08, w - 0.16, 0.9, [(nome, {'tam': 17, 'negrito': True, 'cor': cor, 'depois': 0}),
                                                   (det, {'tam': 12, 'cor': cor})], alinhar=PP_ALIGN.CENTER, meio=True)
    if exemplo and Path(exemplo).exists():
        foto = s.shapes.add_picture(str(exemplo), Inches(ESQ), Inches(2.95), width=Inches(LARG))
        if foto.height > Inches(4.3):  # mantém a figura dentro do slide
            proporcao = Inches(4.3) / foto.height
            foto.height, foto.width = Inches(4.3), int(foto.width * proporcao)
        foto.name = 'Exemplo de inferência'
    texto(s, ESQ, 7.0, LARG, 0.4, 'python -m src.inferencia foto.jpg   ·   --teste N   ·   --camera 0 (extra)',
          tam=14, cor=SUAVE)
    a, b = m['modelos']['28'], m['modelos']['56']
    s.notes_slide.notes_text_frame.text = (
        'Para a demonstração, a imagem pode ser qualquer foto. O problema é que uma foto não se parece com o '
        'Fashion-MNIST, onde a peça é clara, centralizada, sobre fundo preto e tem 28 por 28. Então repetimos os passos '
        'usados para criar a base: passamos para cinza, invertemos se o fundo é claro, achamos a peça com limiar de Otsu '
        'e morfologia, recortamos, centralizamos num quadrado e reduzimos para 28 por 28. Depois a imagem passa pela '
        'mesma função de pré-processamento do treino. A figura mostra a imagem de entrada, a entrada de cada modelo, '
        'a classe prevista com a confiança da predição e a acurácia de cada modelo no teste: '
        f'{pct(a["acuracia_teste"])} e {pct(b["acuracia_teste"])}. A predição roda em CPU em cerca de '
        f'{br(a["ms_por_imagem"], 0)} e {br(b["ms_por_imagem"], 0)} milissegundos por imagem.')


def slide_conclusao(prs, m):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    a, b = m['modelos']['28'], m['modelos']['56']
    c = m['comparacao']
    tempo = (b['tempo_treino_s'] or 0) / (a['tempo_treino_s'] or 1)
    cabecalho(s, 'Conclusões e limitações', 'O upscaling bicúbico não melhorou a CNN e custou mais tempo')
    for i, (titulo, itens) in enumerate([
        ('Conclusões', [
            f'As duas CNNs passam de 80%: {pct(a["acuracia_teste"])} e {pct(b["acuracia_teste"])} no teste.',
            f'Diferença de {br(abs(c["diferenca_pp"]))} p.p. (McNemar p = {br(c["p_valor_mcnemar"], 2)}).',
            f'Treino {br(tempo, 1)}× mais lento em 56×56.',
            'A bicúbica não cria detalhe que a imagem não tem.',
        ]),
        ('Limitações', [
            'Uma seed por condição, sem média entre execuções.',
            'Só a bicúbica foi testada; super-resolução aprendida (dnn_superres) pode diferir.',
            'Fotos reais precisam de fundo liso e peça inteira no quadro.',
            'Peças claras sobre fundo claro segmentam mal.',
        ])]):
        x = ESQ + i * (LARG / 2 + 0.15)
        cartao(s, x, 1.85, LARG / 2 - 0.15, 4.9)
        texto(s, x + 0.3, 2.05, LARG / 2 - 0.75, 4.6,
              [(titulo, {'tam': 22, 'negrito': True, 'cor': DESTAQUE, 'depois': 12})]
              + [(f'• {item}', {'tam': 17, 'depois': 10}) for item in itens])
    s.notes_slide.notes_text_frame.text = (
        'Para fechar: as duas versões cumprem o requisito de 80% com folga, mas ampliar a imagem com interpolação '
        'bicúbica não melhorou a classificação, e o treino ficou bem mais lento. Isso é coerente com o que a bicúbica '
        'faz: ela só estima pixels novos a partir dos vizinhos. As limitações: treinamos uma vez cada condição, só '
        'testamos a bicúbica, e a inferência com fotos depende de um fundo liso para segmentar a peça.')


def slide_webcam(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, 'Webcam ao vivo (extra)', 'Peças reais são reconhecidas; objetos fora das 10 classes também ganham uma classe')
    w = (LARG - 0.4) / 2
    for i, (arquivo, legenda, cor) in enumerate([
            ('webcam_tenis.png', 'Tênis: acerto nas 3 capturas, nos dois modelos', DESTAQUE),
            ('webcam_chave.png', 'Chave de carro: vestido ou bolsa (até 98,4%)', TEXTO)]):
        x = ESQ + i * (w + 0.4)
        imagem = RES / 'inferencia' / arquivo
        if imagem.exists():
            foto = s.shapes.add_picture(str(imagem), Inches(x), Inches(1.75), width=Inches(w))
            if foto.height > Inches(4.4):
                proporcao = Inches(4.4) / foto.height
                foto.height, foto.width = Inches(4.4), int(foto.width * proporcao)
                foto.left = Inches(x) + (Inches(w) - foto.width) // 2
            foto.name = legenda
        texto(s, x, 6.25, w, 0.5, legenda, tam=16, negrito=True, cor=cor, alinhar=PP_ALIGN.CENTER)
    texto(s, ESQ, 6.8, LARG, 0.5, 'O softmax sempre distribui a probabilidade entre as 10 classes: confiança alta não garante que o objeto seja conhecido.',
          tam=14, cor=SUAVE)
    s.notes_slide.notes_text_frame.text = (
        'Este é o extra da webcam: cada quadro é classificado ao vivo, só dentro do quadrado verde. O tênis foi '
        'reconhecido nas três capturas, mesmo com o fundo de tela da cadeira; o modelo 56 ficou acima de 99%. Também testamos '
        'uma chave de carro, que não é nenhuma das 10 classes. A rede sempre responde uma delas, porque o softmax divide a '
        'probabilidade só entre as classes que ela conhece: o modelo 28 disse vestido e o 56 disse bolsa, com até 98% de '
        'confiança. Ou seja, a '
        'confiança não detecta objeto desconhecido; para isso seria preciso um limiar ou uma classe extra. '
        'Outro cuidado: a peça precisa caber inteira no quadrado, senão o recorte muda a forma dela. Essas capturas foram '
        'feitas com a primeira versão da rede; para os modelos atuais, reclassificamos o quadrado recortado das figuras salvas.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exemplo', type=Path, default=RES / 'inferencia' / 'imagem_teste.png',
                        help='figura gerada por src.inferencia para o slide de demonstração')
    args = parser.parse_args()
    metricas = json.loads((RES / 'avaliacao' / 'metricas.json').read_text(encoding='utf-8'))
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide_acuracia(prs, metricas)
    slide_matrizes(prs, metricas)
    slide_classes(prs, metricas)
    slide_inferencia(prs, metricas, args.exemplo)
    slide_webcam(prs)
    slide_conclusao(prs, metricas)
    saida = RAIZ / 'apresentacao' / 'parte_joao.pptx'
    prs.save(saida)
    print('Gerado:', saida)


if __name__ == '__main__':
    main()
