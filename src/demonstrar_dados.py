"""Gera pares visuais e resume a preparação das imagens."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .dados import CLASSES, carregar_fashion_mnist
from .preprocessamento import preparar_imagens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", default="data/fashion-mnist")
    parser.add_argument("--saida", type=Path, default=Path("resultados/exemplos_upscaling.png"))
    args = parser.parse_args()

    dados = carregar_fashion_mnist(args.dados)
    for nome, conjunto in zip(dados._fields, dados):
        print(f"{nome}: {len(conjunto.rotulos)} imagens")

    indices = [np.flatnonzero(dados.treino.rotulos == classe)[0] for classe in range(len(CLASSES))]
    imagens = dados.treino.imagens[indices]
    originais = preparar_imagens(imagens, 28)
    ampliadas = preparar_imagens(imagens, 56)
    print(f"Entradas de exemplo: {originais.shape} e {ampliadas.shape}")
    print(f"Faixa ampliada nos exemplos: [{ampliadas.min():.3f}, {ampliadas.max():.3f}]")

    # Replica pixels e recorta intensidades apenas para a figura.
    linha_original = np.repeat(np.repeat(imagens, 2, axis=1), 2, axis=2)
    linha_ampliada = np.rint(np.clip(ampliadas[..., 0], 0, 1) * 255).astype(np.uint8)
    painel = np.vstack((np.hstack(linha_original), np.hstack(linha_ampliada)))
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.saida), painel):
        raise OSError(f"Não foi possível gravar {args.saida}")
    print(f"Painel salvo em {args.saida}. Acima: original. Abaixo: bicúbica.")


if __name__ == "__main__":
    main()
