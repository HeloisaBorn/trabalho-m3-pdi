"""Gera apresentacao/parte_gustavo.pptx (CNN e treinamento) a partir de resultados/.

Mesmo visual das partes do M2.2 (16:9, Arial, texto 223A38, cartões EEF3F2), para
juntar com as partes da Born e do João Paulo. Rodar de novo após retreinar.
Uso (na raiz do projeto): python apresentacao/gerar_parte_gustavo.py
"""
import csv
import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / 'resultados'
TEXTO, SUAVE, CARTAO, DESTAQUE = (RGBColor.from_string(c) for c in ('223A38', '5B6766', 'EEF3F2', '1F7A6D'))
ESQ, LARG = 0.57, 12.19


def br(v, casas=2):
    return f'{v:.{casas}f}'.replace('.', ',')


def texto(slide, x, y, w, h, linhas, tam=18, cor=TEXTO, negrito=False, alinhar=PP_ALIGN.LEFT, meio=False):
    """Caixa de texto; linhas = str ou lista de str/(str, opções) — um parágrafo cada."""
    caixa = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = caixa.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    if meio:
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, linha in enumerate([linhas] if isinstance(linhas, str) else linhas):
        conteudo, op = (linha, {}) if isinstance(linha, str) else linha
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = op.get('alinhar', alinhar)
        p.space_after = Pt(op.get('depois', 6))
        r = p.add_run()
        r.text = conteudo
        r.font.name = 'Arial'
        r.font.size = Pt(op.get('tam', tam))
        r.font.bold = op.get('negrito', negrito)
        r.font.color.rgb = op.get('cor', cor)
    return caixa


def cartao(slide, x, y, w, h, cor=CARTAO):
    forma = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forma.adjustments[0] = 0.08
    forma.fill.solid()
    forma.fill.fore_color.rgb = cor
    forma.line.fill.background()
    forma.shadow.inherit = False
    return forma


def cabecalho(slide, titulo, subtitulo):
    texto(slide, ESQ, 0.33, LARG, 0.69, titulo, tam=32, negrito=True)
    texto(slide, ESQ, 1.09, LARG, 0.47, subtitulo, tam=20, cor=SUAVE)


def slide_arquitetura(prs, cfg):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, 'Uma CNN para as duas resoluções',
              f'Mesma rede e os mesmos {cfg[28]["parametros"]:,} parâmetros em 28×28 e 56×56'.replace(',', '.'))
    etapas = [('Entrada', '1 canal', '28×28', '56×56'), ('Bloco 1', '64 filtros', '14×14', '28×28'),
              ('Bloco 2', '128 filtros', '7×7', '14×14'), ('Bloco 3', '256 filtros', '3×3', '7×7'),
              ('GAP', 'média por mapa', '256', '256'), ('Densa', 'softmax', '10 classes', '10 classes')]
    w, gap, y = 1.72, 0.37, 1.95
    for i, (nome, det, a, b) in enumerate(etapas):
        x = ESQ + i * (w + gap)
        destaque = nome == 'GAP'
        c = cartao(s, x, y, w, 1.25, DESTAQUE if destaque else CARTAO)
        cor = RGBColor(0xFF, 0xFF, 0xFF) if destaque else TEXTO
        texto(s, x + 0.12, y + 0.12, w - 0.24, 1.0, [(nome, {'tam': 20, 'negrito': True, 'cor': cor, 'depois': 2}),
                                                    (det, {'tam': 14, 'cor': cor})], alinhar=PP_ALIGN.CENTER)
        c.name = f'Etapa {nome}'
        texto(s, x, y + 1.37, w, 0.75, [(a, {'tam': 16, 'depois': 0}), (b, {'tam': 16, 'cor': DESTAQUE})],
              alinhar=PP_ALIGN.CENTER)
        if i:
            seta = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x - gap + 0.06), Inches(y + 0.62),
                                          Inches(x - 0.06), Inches(y + 0.62))
            seta.line.color.rgb = SUAVE
            seta.line.width = Pt(2)
            seta.line._get_or_add_ln().append(seta.line._ln.makeelement(
                '{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd', {'type': 'triangle'}))
    texto(s, ESQ, 4.15, LARG, 0.35, [('Tamanho do mapa:  preto = sem upscaling (28×28)   ·   verde = com upscaling (56×56)',
                                      {'tam': 14, 'cor': SUAVE})])
    cartao(s, ESQ, 4.7, LARG, 0.62)
    texto(s, ESQ + 0.25, 4.7, LARG - 0.5, 0.62,
          [('Bloco = [Conv 3×3 → BatchNorm → ReLU] ×2 → MaxPool 2×2 → Dropout', {'tam': 18, 'negrito': True})],
          meio=True)
    texto(s, ESQ, 5.55, LARG, 1.6, [
        'GAP faz a média de cada mapa, de qualquer tamanho: a camada densa recebe sempre 256 valores.',
        'Com Flatten, a imagem 4× maior teria 4× mais pesos: mudaria a capacidade, não só a resolução.',
        'Duas convoluções 3×3 cobrem 5×5 com menos pesos (18 contra 25) e uma ReLU a mais.',
    ], tam=17)
    milhoes = br(cfg[28]['parametros'] / 1e6, 1)
    s.notes_slide.notes_text_frame.text = (
        'A pergunta do trabalho é se ampliar a imagem ajuda a CNN. Para responder isso, só a resolução pode mudar. '
        f'Por isso as duas versões usam exatamente a mesma rede, com os mesmos {milhoes} milhão de parâmetros. '
        'São três blocos convolucionais, com 64, 128 e 256 filtros; cada um tem duas convoluções 3 por 3 com BatchNorm '
        'e ReLU, um max pooling que divide o tamanho por 2 e dropout. Na linha de baixo estão os tamanhos dos mapas: '
        'em 28 a rede termina com 3 por 3, em 56 com 7 por 7. O que permite a mesma rede nos dois casos é o Global '
        'Average Pooling: ele tira a média de cada um dos 256 mapas, então a camada final recebe sempre 256 números. '
        'Se usássemos Flatten, a imagem maior teria quatro vezes mais pesos na camada densa e a comparação misturaria '
        'resolução com tamanho do modelo. Código: src/modelo.py, função criar_cnn.')


def slide_treino(prs, cfg):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    with open(RES / 'busca_hiperparametros.csv', encoding='utf-8') as f:
        busca = list(csv.DictReader(f))
    accs = sorted(float(b['acc_val_melhor']) * 100 for b in busca)
    cabecalho(s, 'Hiperparâmetros escolhidos na validação',
              f'Grade 3×3 em 28×28: variação de {br(accs[0])}% a {br(accs[-1])}%; o teste não participa da escolha')
    s.shapes.add_picture(str(RES / 'figuras' / 'busca_hiperparametros.png'), Inches(ESQ), Inches(1.8),
                         height=Inches(4.65)).name = 'Mapa de calor da busca'
    x = 7.1
    cartao(s, x, 1.8, ESQ + LARG - x, 4.65)
    c = cfg[28]
    texto(s, x + 0.35, 2.0, ESQ + LARG - x - 0.7, 4.3, [
        ('Escolhido', {'tam': 16, 'cor': SUAVE, 'depois': 0}),
        (f'taxa {c["taxa_inicial"]:g}  ·  dropout {br(c["dropout"], 1)}'.replace('.', ','),
         {'tam': 24, 'negrito': True, 'cor': DESTAQUE, 'depois': 14}),
        ('Protocolo igual nas duas resoluções', {'tam': 18, 'negrito': True, 'depois': 8}),
        ('Validação: 6.000 imagens (10%), seed 42', {'tam': 16}),
        (f'Adam, lote {c["lote"]}, até {c["epocas_max"]} épocas', {'tam': 16}),
        ('Pesos da melhor época de validação', {'tam': 16}),
        (f'Early stopping (paciência {c["paciencia"]}), taxa ÷2', {'tam': 16}),
        ('Augmentation no treino: espelho e deslocamento', {'tam': 16}),
        ('GPU RTX 4060 · Keras 3 + PyTorch', {'tam': 16}),
    ])
    s.notes_slide.notes_text_frame.text = (
        'Para escolher taxa de aprendizado e dropout fizemos uma busca em grade 3 por 3, treinando só em 28 por 28 '
        'porque é mais rápido, com até 15 épocas. O critério é a acurácia de validação, 10% do treino oficial separados '
        'com seed fixa. O teste nunca entra nessa escolha: ele fica para a avaliação do João Paulo. '
        f'A melhor combinação foi taxa {c["taxa_inicial"]:g} e dropout {br(c["dropout"], 1)}, e ela vale para as duas resoluções, '
        f'para manter as regras iguais. Depois cada modelo treina até {c["epocas_max"]} épocas; guardamos os pesos da melhor época de '
        f'validação, o early stopping para se não houver melhora em {c["paciencia"]} épocas, e a taxa cai pela metade quando a perda '
        'de validação estabiliza. No treino, cada lote recebe espelho horizontal e deslocamento aleatório de até 7% do '
        'tamanho; isso reduziu o sobreajuste e, com a rede mais larga, subiu a validação de 94,5% para 95,4% no piloto. Tudo roda em GPU; o arquivo .keras depois roda em CPU na demonstração.')


def slide_resultado(prs, cfg):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    a28, a56 = (cfg[t]['acc_val_melhor'] * 100 for t in (28, 56))
    razao = cfg[56]['tempo_s'] / cfg[28]['tempo_s']
    melhor = 'sem' if a28 >= a56 else 'com'
    cabecalho(s, f'Upscaling: mesma acurácia, {br(razao, 1)}× mais tempo',
              f'Diferença de {br(abs(a28 - a56))} p.p. na validação ({melhor} upscaling à frente), dentro do ruído de uma seed')
    s.shapes.add_picture(str(RES / 'figuras' / 'curvas_treino.png'), Inches(ESQ), Inches(2.5),
                         width=Inches(8.3)).name = 'Curvas de aprendizagem'
    x, w = 9.25, ESQ + LARG - 9.25
    for i, (valor, rotulo, cor) in enumerate([
            (f'{br(a28)}%', 'validação 28×28', TEXTO),
            (f'{br(a56)}%', 'validação 56×56 (bicúbica)', DESTAQUE),
            (f'{cfg[28]["tempo_s"] / 60:.0f} → {cfg[56]["tempo_s"] / 60:.0f} min', 'tempo de treino', TEXTO)]):
        y = 1.85 + i * 1.5
        cartao(s, x, y, w, 1.3)
        texto(s, x + 0.25, y + 0.1, w - 0.5, 1.1, [(valor, {'tam': 32, 'negrito': True, 'cor': cor, 'depois': 0}),
                                                   (rotulo, {'tam': 14, 'cor': SUAVE})], meio=True)
    texto(s, ESQ, 6.45, LARG, 0.8,
          'A bicúbica estima pixels novos a partir dos vizinhos: não acrescenta informação. A acurácia de teste vem a seguir.',
          tam=16, cor=SUAVE)
    s.notes_slide.notes_text_frame.text = (
        f'O resultado do treino: {br(a28)}% de validação sem upscaling e {br(a56)}% com upscaling bicúbico. '
        'Nas curvas, as duas versões andam praticamente juntas. O treino fica uns 2 pontos acima da validação, '
        'e guardamos os pesos da melhor época de validação. A diferença entre as duas é pequena: com 6.000 imagens de validação o erro '
        'padrão é de cerca de 0,3 ponto e treinamos com uma seed só, então não dá para dizer que uma é melhor. '
        f'O que é claro é o custo: o treino em 56 levou {br(razao, 1)} vezes mais tempo, porque cada imagem tem 4 vezes mais pixels. '
        'Isso faz sentido: a interpolação bicúbica só estima pixels novos a partir dos vizinhos, não cria detalhe que '
        'não existia. Agora o João Paulo mostra a acurácia no conjunto de teste e os erros por classe.')


def slide_apoio_batchnorm(prs):
    # Pilotos de src/piloto_batchnorm.py: 10.800 imagens de treino, 1.200 de validação, 6 épocas.
    hist = {}
    for m in ('0.99', '0.9'):
        with open(RES / 'pilotos' / f'momentum_{m}' / 'cnn_28_historico.csv', encoding='utf-8') as f:
            hist[m] = list(csv.DictReader(f))
    pct = lambda m, col: [round(float(l[col]) * 100, 1) for l in hist[m]]
    s = prs.slides.add_slide(prs.slide_layouts[6])
    cabecalho(s, 'Apoio: por que momentum 0,9 no BatchNorm',
              'No piloto, com o padrão 0,99 a validação ficou perto de 10% enquanto o treino passava de 80%')
    dados = CategoryChartData()
    dados.categories = [str(e) for e in range(1, len(hist['0.99']) + 1)]
    dados.add_series('Treino (momentum 0,99)', pct('0.99', 'accuracy'))
    dados.add_series('Validação, momentum 0,99', pct('0.99', 'val_accuracy'))
    dados.add_series('Validação, momentum 0,9', pct('0.9', 'val_accuracy'))
    graf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(ESQ), Inches(1.8), Inches(7.4), Inches(5.1), dados).chart
    graf.has_legend = True
    graf.legend.position = XL_LEGEND_POSITION.BOTTOM
    graf.legend.include_in_layout = False
    graf.legend.font.size = Pt(14)
    graf.value_axis.maximum_scale, graf.value_axis.minimum_scale = 100, 0
    graf.value_axis.has_title = True
    graf.value_axis.axis_title.text_frame.text = 'Acurácia (%)'
    graf.category_axis.has_title = True
    graf.category_axis.axis_title.text_frame.text = 'Época'
    for eixo in (graf.value_axis, graf.category_axis):
        eixo.tick_labels.font.size = Pt(14)
        eixo.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    graf.value_axis.major_gridlines.format.line.color.rgb = RGBColor.from_string('D9E2E0')
    for serie, cor in zip(graf.series, (SUAVE, RGBColor.from_string('E0261B'), DESTAQUE)):
        serie.format.line.color.rgb = cor
        serie.format.line.width = Pt(2.5)
        serie.marker.format.fill.solid()
        serie.marker.format.fill.fore_color.rgb = cor
        serie.marker.format.line.color.rgb = cor
        serie.smooth = False
    x = 8.35
    cartao(s, x, 1.8, ESQ + LARG - x, 5.1)
    texto(s, x + 0.3, 2.0, ESQ + LARG - x - 0.6, 4.7, [
        ('No treino, o BatchNorm usa a média do lote.', {'tam': 17}),
        ('Na validação, usa médias móveis acumuladas.', {'tam': 17, 'depois': 12}),
        ('Com 0,99, essas médias levam centenas de passos para acompanhar os pesos.', {'tam': 17, 'depois': 12}),
        ('Efeito colateral: a perda de validação "subia" e o ReduceLROnPlateau cortava a taxa à toa.', {'tam': 17}),
    ])
    s.notes_slide.notes_text_frame.text = (
        'Slide de apoio, para perguntas. No teste piloto a rede aprendia no treino, mas a validação ficava em 10%, que é '
        'chute com 10 classes. O motivo: no treino o BatchNorm normaliza com a média do próprio lote; na validação usa '
        'médias móveis, que com momentum 0,99 demoram centenas de passos para alcançar os pesos que mudam rápido no '
        f'começo. Com 0,9 as médias acompanham e a validação já sai de {br(pct("0.9", "val_accuracy")[0], 1)}% na '
        'primeira época. Esse era o único ajuste feito antes da busca em grade.')


def main():
    cfg = {t: json.loads((RES / 'modelos' / f'cnn_{t}_config.json').read_text(encoding='utf-8')) for t in (28, 56)}
    assert cfg[28]['parametros'] == cfg[56]['parametros'], 'as duas condições devem usar a mesma rede'
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide_arquitetura(prs, cfg)
    slide_treino(prs, cfg)
    slide_resultado(prs, cfg)
    slide_apoio_batchnorm(prs)
    saida = RAIZ / 'apresentacao' / 'parte_gustavo.pptx'
    prs.save(saida)
    print('Gerado:', saida)


if __name__ == '__main__':
    main()
