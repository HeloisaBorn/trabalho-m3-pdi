"""Redesenha os slides 6, 9 e 10 do deck final trocando tabelas por imagens e diagramas.

- slide 6: arquitetura como diagrama, com o tamanho dos mapas em cada bloco para 28 e 56;
- slide 9: onde os modelos discordam, com imagens reais do teste que só um dos dois acerta;
- slide 10: o que a rede enxerga (antes no apoio), com a entrada e os mapas do bloco 1.

Cada slide é montado em HTML no estilo de terminal dos outros e fotografado com Edge ou Chrome headless.
O script troca imagem e notas no apresentacao_m3.pptx e remove o slide de apoio dos mapas, que passa
para o principal. Pode rodar de novo: identifica os slides pelas notas.

    python apresentacao/gerar_slides_visuais.py
"""
import base64
import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src.avaliacao import mcnemar  # noqa: E402
from src.dados import CLASSES, carregar_fashion_mnist  # noqa: E402

FIGURAS = RAIZ / 'apresentacao' / 'figuras'
DECK = RAIZ / 'apresentacao' / 'apresentacao_m3.pptx'
NAVEGADORES = [r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
               r'C:\Program Files\Google\Chrome\Application\chrome.exe']

# paleta Campbell, a mesma dos outros slides
FUNDO, BARRA, JANELA, PAINEL, BORDA = '#14161b', '#202125', '#0c0c0c', '#121316', '#34363c'
BRANCO, TEXTO, SUAVE, VERDE = '#f2f2f2', '#cccccc', '#8a8a8a', '#16c60c'
C28, C56 = '#61d6d6', '#f9f1a5'
PECAS_DE_CIMA = [0, 2, 4, 6]  # camiseta, pulôver, casaco, camisa


def br(v, casas=2, sinal=False):
    return (f'{v:+.{casas}f}' if sinal else f'{v:.{casas}f}').replace('.', ',')


def milhar(n):
    return f'{n:,}'.replace(',', '.')


def png_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def janela(aba, comando, titulo, comentario, corpo, rodape):
    """Página 1920×1080 com a moldura de terminal; corpo e rodapé já em HTML."""
    prog, _, resto = comando.partition(' ')
    linhas = ''.join(f'<div><span style="color:{VERDE}">&gt;</span> {l}</div>' for l in rodape[:-1])
    return f'''<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=block" rel="stylesheet">
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{width:1920px;height:1080px;background:{FUNDO};font-family:'JetBrains Mono',Consolas,monospace;color:{TEXTO};position:relative;overflow:hidden}}
.janela{{position:absolute;left:73px;top:57px;width:1774px;height:966px;background:{JANELA};border:2px solid {BORDA};border-radius:12px;overflow:hidden}}
.barra{{height:60px;background:{BARRA};position:relative;display:flex;align-items:flex-end;padding-left:15px;gap:22px}}
.aba{{height:49px;padding:0 20px;background:{JANELA};border-radius:8px 8px 0 0;color:{BRANCO};font-size:24px;line-height:49px;white-space:pre}}
.mais{{font-size:30px;color:{TEXTO};align-self:center}}
.ctl{{position:absolute;top:12px;font-size:26px;color:{TEXTO}}}
.c{{position:absolute;left:57px;right:57px;white-space:pre}}
.cartao{{background:{PAINEL};border:2px solid {BORDA};border-radius:8px;position:absolute}}
.rodape{{position:absolute;left:57px;right:57px;font-size:26px;color:{BRANCO};line-height:1.7}}
</style></head><body><div class="janela">
<div class="barra"><div class="aba"><span style="color:{SUAVE}">&gt;_</span>  {aba}  <span style="color:{SUAVE}">×</span></div><div class="mais">+</div>
<div class="ctl" style="left:1573px">─</div><div class="ctl" style="left:1648px">☐</div><div class="ctl" style="left:1726px">✕</div></div>
<div class="c" style="top:90px;font-size:26px">PS C:\\pdi\\trab-m3&gt; <span style="color:{C56}">{prog}</span> {resto}</div>
<div class="c" style="top:128px;font-size:58px;font-weight:700;color:{BRANCO}">{titulo}</div>
<div class="c" style="top:206px;font-size:26px;color:{VERDE}"># {comentario}</div>
{corpo}
<div class="rodape" style="top:{rodape[-1]}px">{linhas}</div>
</div></body></html>'''


# ---------------------------------------------------------------- desenho em SVG

AZUL, ROXO, VERMELHO, CINZA = '#3b78ff', '#b4009e', '#e74856', '#8a8a8a'


def txt(x, y, s, cor=TEXTO, tam=24, peso=400, anc='middle'):
    return f'<text x="{x}" y="{y}" fill="{cor}" font-size="{tam}" font-weight="{peso}" text-anchor="{anc}">{s}</text>'


def seta(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#6b6d73" stroke-width="3" marker-end="url(#seta)"/>'


def svg(largura, altura, elementos):
    return (f'<svg width="{largura}" height="{altura}" font-family="JetBrains Mono, Consolas, monospace">'
            f'<defs><marker id="seta" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="#6b6d73"/></marker></defs>{"".join(elementos)}</svg>')


# ---------------------------------------------------------------- slide 6: arquitetura

def diagrama_rede():
    cols = [250, 540, 800, 1035, 1275, 1490]  # entrada, bloco 1, 2, 3, GAP, densa
    linhas = {28: (C28, 100, [28, 14, 7, 3]), 56: (C56, 250, [56, 28, 14, 7])}
    rotulo_y = {28: 160, 56: 340}
    canais, escala, centro = [1, 64, 128, 256], 2.1, 175
    el = [txt(x, 32, n, SUAVE, 22) for x, n in zip(cols, ['entrada', 'bloco 1', 'bloco 2', 'bloco 3', 'GAP', 'densa'])]
    el.append(f'<rect x="{cols[1] - 100}" y="46" width="200" height="306" rx="10" fill="none" '
              f'stroke="{AZUL}" stroke-width="2" stroke-dasharray="8 6"/>')  # o bloco aberto na faixa de baixo
    for tam, (cor, yc, lados) in linhas.items():
        el.append(txt(30, yc + 10, f'{tam} × {tam}', cor, 28, 700, 'start'))
        for k, (x, lado, ch) in enumerate(zip(cols, lados, canais)):
            s = max(lado * escala, 9)
            camadas = 1 if k == 0 else 3
            for j in reversed(range(camadas)):  # pilha deslocada sugere os canais
                d = j * 7
                el.append(f'<rect x="{x - s / 2 + d}" y="{yc - s / 2 - d}" width="{s}" height="{s}" fill="{cor}" '
                          f'fill-opacity="{0.10 + 0.08 * (camadas - j)}" stroke="{cor}" stroke-width="2"/>')
            el.append(txt(x, rotulo_y[tam], f'{lado}×{lado}×{ch}', cor, 22))
            if k < 3:
                el.append(seta(x + s / 2 + 26, yc, cols[k + 1] - 62, yc))
            else:
                el.append(seta(x + s / 2 + 26, yc, cols[4] - 22, (yc + centro) / 2))
    el += [f'<rect x="{cols[4] - 14}" y="70" width="28" height="230" fill="{BRANCO}" fill-opacity="0.85" rx="3"/>',
           txt(cols[4], rotulo_y[56], '256', BRANCO, 24, 700), seta(cols[4] + 30, centro, cols[5] - 40, centro),
           txt(cols[5], rotulo_y[56], '10 · softmax', BRANCO, 24, 700),
           f'<line x1="20" y1="366" x2="1636" y2="366" stroke="{BORDA}" stroke-width="2"/>',
           txt(30, 402, 'parâmetros', SUAVE, 22, anc='start')]
    el += [f'<rect x="{cols[5] - 11}" y="{86 + i * 18}" width="22" height="14" fill="{VERDE}" fill-opacity="0.8" rx="2"/>'
           for i in range(10)]
    el += [txt(x, 402, milhar(p), BRANCO, 24) for x, p in zip(cols, [0, 37952, 222208, 886784, 0, 2570])]
    return svg(1656, 416, el)


def faixa_bloco():
    ops = [('Conv 3×3', 'detecta bordas', AZUL), ('BatchNorm', 'normaliza', CINZA), ('ReLU', 'zera negativos', CINZA),
           ('Conv 3×3', 'combina padrões', AZUL), ('BatchNorm', 'normaliza', CINZA), ('ReLU', 'zera negativos', CINZA),
           ('MaxPool 2×2', 'metade do lado', ROXO), ('Dropout 0,3', 'desliga 30%', VERMELHO)]
    larg, passo, y0 = 172, 202, 66
    el = [f'<text x="30" y="38" font-size="24"><tspan fill="{AZUL}" font-weight="700">bloco 1 por dentro</tspan>'
          f'<tspan fill="{SUAVE}">  · exemplo com a entrada 28 × 28 × 1; os blocos 2 e 3 repetem com 128 e 256 filtros</tspan></text>']
    for i, (nome, o_que, cor) in enumerate(ops):
        x = 30 + i * passo
        el += [f'<rect x="{x}" y="{y0}" width="{larg}" height="96" rx="8" fill="{cor}" fill-opacity="0.16" '
               f'stroke="{cor}" stroke-width="2"/>',
               txt(x + larg / 2, y0 + 40, nome, BRANCO, 22, 700), txt(x + larg / 2, y0 + 72, o_que, TEXTO, 18)]
        if i < len(ops) - 1:
            el.append(seta(x + larg + 4, y0 + 48, x + passo - 6, y0 + 48))
    # formato do tensor depois de cada etapa, para o exemplo de 28 × 28
    for ini, fim, forma in [(0, 2, '28×28×64'), (3, 5, '28×28×64'), (6, 6, '14×14×64'), (7, 7, '14×14×64')]:
        a, b = 30 + ini * passo, 30 + fim * passo + larg
        el += [f'<path d="M{a},{y0 + 110} v10 H{b} v-10" fill="none" stroke="{C28}" stroke-width="2"/>',
               txt((a + b) / 2, y0 + 150, forma, C28, 22)]
    return svg(1656, 232, el)


def slide_arquitetura():
    corpo = (f'<div class="cartao" style="left:57px;top:268px;width:1660px;height:420px">{diagrama_rede()}</div>'
             f'<div class="cartao" style="left:57px;top:706px;width:1660px;height:236px;border:2px dashed {AZUL}">'
             f'{faixa_bloco()}</div>')
    return janela('gustavo · modelo.ps1 · 06/15', 'python -c "criar_cnn(28).summary()"',
                  'Uma rede para as duas entradas',
                  'o GAP faz a média de cada mapa: 256 números e 1.149.514 parâmetros nas duas', corpo, [960])


NOTAS_6 = (
    'Obrigado, Heloisa. As duas condições usam exatamente a mesma rede. Embaixo, o bloco 1 aberto: duas vezes '
    'convolução 3 por 3, BatchNorm e ReLU; depois o max pooling corta o lado pela metade e o dropout desliga 30% '
    'das ativações no treino. Os blocos 2 e 3 repetem isso com 128 e 256 filtros: em 28 a rede termina com 3 por 3, '
    'em 56 com 7 por 7. O Global Average Pooling tira a média de cada um dos 256 mapas, então a camada final recebe '
    '256 números nas duas resoluções, e as duas têm o mesmo número de parâmetros: 1.149.514.'
)


# ---------------------------------------------------------------- slide 9: discordâncias

def ler_predicoes():
    with open(RAIZ / 'resultados' / 'avaliacao' / 'predicoes_teste.csv', encoding='utf-8') as f:
        linhas = list(csv.DictReader(f))
    col = lambda nome: np.array([int(l[nome]) for l in linhas])
    return col('indice'), col('real'), col('previsto_28'), col('previsto_56')


def ler_seeds():
    """Δ de acurácia no teste (56 - 28, em p.p.) e p do McNemar de cada seed."""
    acc = {}
    with open(RAIZ / 'resultados' / 'seeds' / 'resumo_seeds.csv', encoding='utf-8') as f:
        for l in csv.DictReader(f):
            acc.setdefault(l['seed'], {})[l['tamanho']] = 100 * float(l['acc_teste'])
    mc = json.loads((RAIZ / 'resultados' / 'seeds' / 'comparacao_seeds.json').read_text(encoding='utf-8'))['mcnemar_teste']
    return {s: (acc[s]['56'] - acc[s]['28'], mc[s]['p_valor']) for s in sorted(acc)}


def razao_tempo():
    c = json.loads((RAIZ / 'resultados' / 'seeds' / 'comparacao_seeds.json').read_text(encoding='utf-8'))['condicoes']
    return c['56']['tempo_s']['media'] / c['28']['tempo_s']['media']


def resumo_discordancias():
    indice, real, p28, p56 = ler_predicoes()
    a, b = real == p28, real == p56
    discorda = a ^ b
    return {'indice': indice, 'real': real, 'p28': p28, 'p56': p56, 'so28': a & ~b, 'so56': ~a & b,
            'mc': mcnemar(a, b), 'cima': np.isin(real[discorda], PECAS_DE_CIMA).mean()}


def fileira_exemplos(imagens, r, mascara, previsto_outro, outro, cor, rng):
    escolhidos = rng.choice(np.flatnonzero(mascara), 5, replace=False)
    escolhidos = escolhidos[np.argsort(r['real'][escolhidos], kind='stable')]
    celulas = []
    for i in escolhidos:
        img = Image.fromarray(imagens[r['indice'][i]]).resize((112, 112), Image.NEAREST)
        celulas.append(
            f'<div style="width:144px;text-align:center"><img src="{png_uri(img)}" style="width:112px;height:112px;'
            f'border:2px solid {BORDA}"><div style="font-size:19px;color:{BRANCO};margin-top:2px">'
            f'{CLASSES[r["real"][i]]}</div><div style="font-size:17px;color:{SUAVE}">{outro}: '
            f'<span style="color:{cor}">{CLASSES[previsto_outro[i]]}</span></div></div>')
    return f'<div style="display:flex;justify-content:space-between;padding:0 24px">{"".join(celulas)}</div>'


def barras_por_classe(r):
    so28 = np.bincount(r['real'][r['so28']], minlength=10)
    so56 = np.bincount(r['real'][r['so56']], minlength=10)
    ordem = np.argsort(-(so28 + so56), kind='stable')
    linhas = [(CLASSES[k], so28[k], so56[k], k in PECAS_DE_CIMA) for k in ordem[:7]]
    linhas.append(('outras', so28[ordem[7:]].sum(), so56[ordem[7:]].sum(), False))
    meio, folga, escala = 505, 92, 300 / max(max(a, b) for _, a, b, _ in linhas)
    el = [txt(meio - folga, 34, '← só o 28 acerta', C28, 22, 700, 'end'), txt(meio, 34, 'classe', SUAVE, 20),
          txt(meio + folga, 34, 'só o 56 acerta →', C56, 22, 700, 'start')]
    for i, (nome, a, b, cima) in enumerate(linhas):
        y = 74 + i * 36
        if cima:
            el.append(f'<rect x="16" y="{y - 18}" width="978" height="36" fill="{BRANCO}" fill-opacity="0.05"/>')
        el += [txt(meio, y + 7, nome, BRANCO if cima else TEXTO, 21),
               f'<rect x="{meio - folga - a * escala}" y="{y - 12}" width="{a * escala}" height="24" fill="{C28}" rx="3"/>',
               f'<rect x="{meio + folga}" y="{y - 12}" width="{b * escala}" height="24" fill="{C56}" rx="3"/>',
               txt(meio - folga - a * escala - 10, y + 8, a, C28, 22, anc='end'),
               txt(meio + folga + b * escala + 10, y + 8, b, C56, 22, anc='start')]
    el.append(txt(30, 370, f'faixa clara: peças de cima, {br(100 * r["cima"], 0)}% das discordâncias', SUAVE, 20, anc='start'))
    return svg(1006, 392, el)


def painel_mcnemar(r):
    a, b, p = r['mc']['so_a'], r['mc']['so_b'], r['mc']['p_valor']
    seeds = ler_seeds()
    outras = [s for s in seeds if s != '42']
    linha = lambda s: f'<div style="font-size:22px;color:{TEXTO};margin-top:10px">{s}</div>'
    return (
        f'<div style="padding:16px 26px">'
        f'<div style="font-size:22px;color:{SUAVE}">McNemar exato · seed 42</div>'
        f'<div style="position:relative;display:flex;height:46px;margin-top:16px;font-size:24px;font-weight:700;color:{JANELA}">'
        f'<div style="flex:{a};background:{C28};border-radius:4px 0 0 4px;padding-left:12px;line-height:46px">{a}</div>'
        f'<div style="flex:{b};background:{C56};border-radius:0 4px 4px 0;padding-right:12px;line-height:46px;text-align:right">{b}</div>'
        f'<div style="position:absolute;left:50%;top:-8px;bottom:-8px;border-left:3px solid {BRANCO}"></div></div>'
        f'<div style="font-size:18px;color:{SUAVE};text-align:center;margin-top:10px">linha branca = empate perfeito</div>'
        f'<div style="margin-top:10px"><span style="font-size:48px;font-weight:700;color:{BRANCO}">p = {br(p)}</span>'
        f'<span style="font-size:24px;color:{VERDE}">  # sem diferença</span></div>'
        f'<div style="border-top:2px solid {BORDA};margin-top:8px;padding-top:0"></div>'
        + linha('Δ nas 3 seeds: ' + ' · '.join(br(seeds[s][0], sinal=True) for s in seeds) + ' p.p.')
        + linha(f'p nas seeds {" e ".join(outras)}: {" e ".join(br(seeds[s][1], 3 if seeds[s][1] < 0.05 else 2) for s in outras)}')
        + linha('Bonferroni (α = 0,017): nenhuma abaixo')
        + '</div>')


def slide_discordancias(r):
    imagens = carregar_fashion_mnist(RAIZ / 'data' / 'fashion-mnist').teste.imagens
    rng = np.random.default_rng(42)
    total = int(r['so28'].sum() + r['so56'].sum())
    partes = []
    for k, (mascara, cor, outro_cor, tam, outro, prev_outro) in enumerate([
            (r['so28'], C28, C56, '28 × 28', '56', r['p56']), (r['so56'], C56, C28, '56 × 56', '28', r['p28'])]):
        partes.append(
            f'<div class="cartao" style="left:{57 + k * 845}px;top:268px;width:815px;height:262px">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;padding:10px 26px 8px">'
            f'<span style="font-size:26px;font-weight:700;color:{cor}">só o {tam} acerta</span>'
            f'<span style="font-size:42px;font-weight:700;color:{cor}">{int(mascara.sum())}</span></div>'
            f'{fileira_exemplos(imagens, r, mascara, prev_outro, outro, outro_cor, rng)}</div>')
    partes += [f'<div class="cartao" style="left:57px;top:548px;width:1010px;height:396px">{barras_por_classe(r)}</div>',
               f'<div class="cartao" style="left:1087px;top:548px;width:630px;height:396px">{painel_mcnemar(r)}</div>']
    return janela('gustavo · discordancias.ps1 · 09/15', 'python -m src.avaliacao --cpu',
                  'Onde os modelos discordam',
                  f'em {total} das 10.000 imagens de teste só um dos dois acerta · seed 42', ''.join(partes), [960])


def notas_9(r):
    seeds = ler_seeds()
    a, b = r['mc']['so_a'], r['mc']['so_b']
    return (
        f'Repetimos tudo com três seeds; aqui está a seed 42 imagem a imagem. Em {a + b} das 10 mil imagens só um dos '
        f'modelos acerta: {a} a favor do 28, {b} a favor do 56. Embaixo, por classe: as barras dos dois lados quase se '
        f'espelham, e {br(100 * r["cima"], 0)}% são camisa, pulôver, camiseta e casaco, difíceis de separar até para '
        f'uma pessoa. O McNemar transforma o placar em número: p = {br(r["mc"]["p_valor"])}, empate. Nas três seeds a '
        f'diferença foi de {", ".join(br(d, sinal=True) for d, _ in seeds.values())} ponto; a seed 43 teve '
        f'p = {br(seeds["43"][1], 3)}, mas com Bonferroni o limite é 0,017 e nenhuma fica abaixo.'
    )


# ---------------------------------------------------------------- slide 10: mapas

def slide_mapas():
    cartoes = []
    for k, (tam, mapa, cor, nota) in enumerate([
            (28, 14, C28, '196 posições por mapa · contorno em blocos'),
            (56, 28, C56, '784 posições por mapa · 4× mais contas')]):
        uri = lambda nome: (FIGURAS / nome).as_uri()
        cartoes.append(
            f'<div class="cartao" style="left:{57 + k * 845}px;top:268px;width:815px;height:530px;padding:18px 26px">'
            f'<div style="font-size:28px;font-weight:700;color:{cor}">{tam} × {tam} → mapas de {mapa} × {mapa}</div>'
            f'<div style="display:flex;align-items:center;gap:22px;margin-top:22px">'
            f'<img src="{uri(f"peca_{tam}.png")}" style="width:270px;height:270px;border:2px solid {BORDA}">'
            f'<span style="font-size:40px;color:{SUAVE}">→</span>'
            f'<img src="{uri(f"mapas_{tam}.png")}" style="width:380px;height:380px;border:2px solid {BORDA}"></div>'
            f'<div style="font-size:22px;color:{TEXTO};margin-top:14px">{nota}</div></div>')
    rodape = ['mesmo contorno e mesma sola: a bicúbica cria pixels, não detalhe novo',
              f'4× mais posições por camada → {br(razao_tempo(), 1)}× mais tempo de treino, mesma acurácia', 822]
    return janela('gustavo · mapas.ps1 · 10/15', 'python -m apresentacao.gerar_figuras', 'O que a rede enxerga',
                  'a mesma bota: entrada e os 4 mapas mais ativos no fim do bloco 1', ''.join(cartoes), rodape)


def notas_10():
    return (
        'Por que ampliar não ajuda? São os quatro mapas mais ativos de cada rede depois do primeiro bloco, para a '
        'mesma bota. As duas destacam o contorno e a sola. Em 28 o mapa tem 14 por 14 e o contorno aparece em blocos; '
        'em 56 o mapa tem 28 por 28 e o contorno fica mais liso. Mas é o mesmo contorno: a bicúbica cria pixels, não '
        'detalhe novo. A rede só tem quatro vezes mais posições para processar em cada camada, por isso o treino levou '
        f'{br(razao_tempo(), 1)} vezes mais tempo e não acertou mais. O João mostra agora a avaliação completa no teste.'
    )


# ---------------------------------------------------------------- captura e deck

def capturar(html, png):
    nav = next((n for n in NAVEGADORES if Path(n).exists()), None) or shutil.which('msedge') or shutil.which('chrome')
    if not nav:
        raise SystemExit('Edge ou Chrome não encontrado para o screenshot')
    with tempfile.TemporaryDirectory() as tmp:
        pagina = Path(tmp) / 'slide.html'
        pagina.write_text(html, encoding='utf-8')
        subprocess.run([nav, '--headless=new', '--disable-gpu', '--hide-scrollbars', f'--user-data-dir={tmp}/perfil',
                        '--allow-file-access-from-files', '--window-size=1920,1080', '--virtual-time-budget=10000',
                        f'--screenshot={png}', pagina.as_uri()], check=True, capture_output=True, timeout=120)


def trocar(slide, png, notas):
    foto = slide.shapes[0]
    assert foto.shape_type == 13, 'o slide devia ser uma imagem só'
    slide.part.related_part(foto._element.blipFill.blip.rEmbed)._blob = png.read_bytes()
    slide.notes_slide.notes_text_frame.text = notas


def remover(prs, slide):
    lista = prs.slides._sldIdLst
    for sid in lista:
        if prs.slides.get(int(sid.get('id'))) is slide:
            prs.part.drop_rel(sid.rId)
            lista.remove(sid)
            return


def montar_deck(pngs, notas):
    prs = Presentation(DECK)
    fala = lambda i: prs.slides[i].notes_slide.notes_text_frame.text
    apoio = [s for s in list(prs.slides)[15:] if s.notes_slide.notes_text_frame.text.startswith('Isto ajuda a entender')]
    for s in apoio:  # os mapas saem do apoio e entram no slide 10
        remover(prs, s)
    assert fala(5).startswith('Obrigado, Heloisa') and fala(10).startswith('Obrigado, Gustavo'), 'deck fora do esperado'
    for i, png, n in zip((5, 8, 9), pngs, notas):
        trocar(prs.slides[i], png, n)
    prs.save(DECK)
    return len(prs.slides)


def main():
    r = resumo_discordancias()
    slides = [(slide_arquitetura(), 'slide06_arquitetura.png', NOTAS_6),
              (slide_discordancias(r), 'slide09_discordancias.png', notas_9(r)),
              (slide_mapas(), 'slide10_mapas.png', notas_10())]
    for html, nome, _ in slides:
        capturar(html, FIGURAS / nome)
        print('gerado', nome)
    if '--sem-deck' not in sys.argv:
        n = montar_deck([FIGURAS / nome for _, nome, _ in slides], [n for *_, n in slides])
        print(f'{DECK.name}: slides 6, 9 e 10 trocados, {n} slides')


if __name__ == '__main__':
    main()
