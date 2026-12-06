"""Gera as imagens de comparação 28×28 contra 56×56 usadas nos slides da parte CNN e treino.

Saída em apresentacao/figuras/ (PNG):
- peca_28.png, peca_56.png: a mesma bota do Fashion-MNIST, original e ampliada por bicúbica;
- zoom_28.png, zoom_56.png: o mesmo trecho da bota, com a grade de pixels desenhada por cima;
- mapas_28.png, mapas_56.png: os 4 mapas mais ativos na saída do bloco 1 de cada modelo treinado.

A entrada dos modelos vem de src.preprocessamento.preparar_imagens, a mesma do treino.
As imagens são ampliadas sem suavizar (vizinho mais próximo) só para exibição: cada quadrado é um pixel real.
Uso (na raiz do projeto, com os modelos em resultados/modelos/):
    KERAS_BACKEND=torch python -m apresentacao.gerar_figuras
"""
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageDraw

from src.preprocessamento import preparar_imagens

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = Path(__file__).resolve().parent / 'figuras'
CLASSE_BOTA = 9
ZOOM = (13, 12, 9)  # linha, coluna e lado (em pixels de 28×28) do trecho ampliado: a fivela da bota
FUNDO = (10, 22, 40)  # marinho do modelo de slides, usado na grade e entre os mapas
AZUL = np.array([(10, 22, 40), (26, 90, 216), (47, 123, 255), (243, 246, 251)], dtype=float)


def cinza(img):
    return np.uint8(np.clip(img, 0, 1) * 255)


def ampliar(img, px):
    """Amplia por vizinho mais próximo até px de lado, para os pixels aparecerem."""
    return Image.fromarray(img).resize((px, px), Image.NEAREST)


def grade(img, celulas):
    """Desenha a grade de pixels sobre uma imagem já ampliada."""
    img = img.convert('RGB')
    d = ImageDraw.Draw(img)
    passo = img.width / celulas
    for i in range(1, celulas):
        p = round(i * passo)
        d.line([(p, 0), (p, img.height)], fill=FUNDO, width=2)
        d.line([(0, p), (img.width, p)], fill=FUNDO, width=2)
    return img


def colorir(mapa):
    """Mapa de ativação normalizado em [0, 1] -> RGB na rampa marinho -> azul -> branco."""
    v = np.clip(mapa, 0, 1) * (len(AZUL) - 1)
    i = np.minimum(v.astype(int), len(AZUL) - 2)
    t = (v - i)[..., None]
    return np.uint8(AZUL[i] * (1 - t) + AZUL[i + 1] * t)


def mosaico(mapas, px=520, espaco=24):
    """4 mapas em 2×2, cada um ampliado sem suavizar, separados por faixas de fundo."""
    lado = (px - espaco) // 2
    tela = Image.new('RGB', (px, px), FUNDO)
    for k, m in enumerate(mapas):
        m = (m - m.min()) / (np.ptp(m) or 1)
        tela.paste(Image.fromarray(colorir(m)).resize((lado, lado), Image.NEAREST),
                   ((k % 2) * (lado + espaco), (k // 2) * (lado + espaco)))
    return tela


def mapas_bloco1(caminho, entrada):
    """Saída do 1º MaxPooling (fim do bloco 1) para uma imagem HxWx1; devolve os 4 canais de maior variância."""
    modelo = keras.saving.load_model(caminho)
    pool = next(c for c in modelo.layers if isinstance(c, keras.layers.MaxPooling2D))
    saida = keras.ops.convert_to_numpy(keras.Model(modelo.input, pool.output)(entrada[None]))[0]
    canais = np.argsort(saida.reshape(-1, saida.shape[-1]).var(axis=0))[::-1][:4]
    return [saida[..., c] for c in canais]


def main():
    SAIDA.mkdir(exist_ok=True)
    (x, y), _ = keras.datasets.fashion_mnist.load_data()
    bota = x[np.flatnonzero(y == CLASSE_BOTA)[:1]]
    entradas = {t: preparar_imagens(bota, t)[0] for t in (28, 56)}
    img28, img56 = entradas[28][..., 0], entradas[56][..., 0]

    ampliar(cinza(img28), 560).save(SAIDA / 'peca_28.png')
    ampliar(cinza(img56), 560).save(SAIDA / 'peca_56.png')

    lin, col, lado = ZOOM
    trecho28 = img28[lin:lin + lado, col:col + lado]
    trecho56 = img56[2 * lin:2 * (lin + lado), 2 * col:2 * (col + lado)]
    grade(ampliar(cinza(trecho28), 540), lado).save(SAIDA / 'zoom_28.png')
    grade(ampliar(cinza(trecho56), 540), 2 * lado).save(SAIDA / 'zoom_56.png')

    for t, entrada in entradas.items():
        mapas = mapas_bloco1(RAIZ / 'resultados' / 'modelos' / f'cnn_{t}.keras', entrada)
        assert mapas[0].shape == (t // 2, t // 2), mapas[0].shape
        mosaico(mapas).save(SAIDA / f'mapas_{t}.png')
    print('Figuras em', SAIDA)


if __name__ == '__main__':
    main()
