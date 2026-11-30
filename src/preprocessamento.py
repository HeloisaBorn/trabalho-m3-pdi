"""Transformações compartilhadas por treino, avaliação e inferência."""

import cv2
import numpy as np


def preparar_imagens(imagens: np.ndarray, tamanho: int = 28) -> np.ndarray:
    """Converte um lote uint8 (N, 28, 28) para float32 (N, tamanho, tamanho, 1)."""
    if tamanho not in (28, 56):
        raise ValueError("O tamanho deve ser 28 ou 56.")
    if imagens.ndim != 3 or imagens.shape[1:] != (28, 28) or imagens.dtype != np.uint8:
        raise ValueError("Esperado um lote uint8 com formato (N, 28, 28).")

    normalizadas = imagens.astype(np.float32) / np.float32(255)
    if tamanho == 28:
        return normalizadas[..., None]

    # Preserva os valores produzidos pela interpolação bicúbica.
    ampliadas = np.empty((len(imagens), tamanho, tamanho, 1), dtype=np.float32)
    for destino, imagem in zip(ampliadas, normalizadas):
        destino[..., 0] = cv2.resize(imagem, (tamanho, tamanho), interpolation=cv2.INTER_CUBIC)
    return ampliadas
