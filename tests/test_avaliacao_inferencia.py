"""Confere as métricas da avaliação e a adaptação de imagens da inferência.

Uso (na raiz do projeto): python -m unittest discover -s tests -v
"""
import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.avaliacao import intervalo_95, matriz_confusao, mcnemar, metricas_por_classe, principais_confusoes
from src.inferencia import adaptar_imagem, classificar, ler_imagem, para_cinza


def camiseta_em_fundo(claro: bool, tamanho=(300, 400)) -> np.ndarray:
    """Foto sintética BGR: um "T" (camiseta) fora do centro, com ruído de câmera."""
    rng = np.random.default_rng(0)
    fundo, peca = (225, 40) if claro else (25, 210)
    foto = np.full((*tamanho, 3), fundo, np.uint8)
    cv2.rectangle(foto, (80, 50), (220, 100), (peca,) * 3, -1)    # mangas
    cv2.rectangle(foto, (110, 50), (190, 260), (peca,) * 3, -1)   # corpo
    ruido = rng.normal(0, 6, foto.shape)
    return np.clip(foto + ruido, 0, 255).astype(np.uint8)


class MetricasTests(unittest.TestCase):
    def test_matriz_e_metricas_por_classe(self):
        reais = np.array([0, 0, 0, 1, 1, 2])
        previstos = np.array([0, 0, 1, 1, 1, 0])
        m = matriz_confusao(reais, previstos, n_classes=3)
        np.testing.assert_array_equal(m, [[2, 1, 0], [0, 2, 0], [1, 0, 0]])
        r = metricas_por_classe(m)
        np.testing.assert_allclose(r["precisao"], [2 / 3, 2 / 3, 0])
        np.testing.assert_allclose(r["revocacao"], [2 / 3, 1, 0])
        np.testing.assert_allclose(r["f1"], [2 / 3, 0.8, 0])  # classe nunca prevista: F1 0, sem divisão por zero
        np.testing.assert_array_equal(r["suporte"], [3, 2, 1])

    def test_mcnemar_exato(self):
        # 1 contra 9 discordâncias: p = 2 * (C(10,0) + C(10,1)) / 2^10
        a = np.array([True] * 1 + [False] * 9 + [True] * 50)
        b = np.array([False] * 1 + [True] * 9 + [True] * 50)
        r = mcnemar(a, b)
        self.assertEqual((r["so_a"], r["so_b"]), (1, 9))
        self.assertAlmostEqual(r["p_valor"], 2 * 11 / 1024)
        self.assertEqual(mcnemar(a, a)["p_valor"], 1.0)
        # Muitas discordâncias (inteiros grandes) não podem estourar o float.
        grande = mcnemar(np.r_[np.ones(800, bool), np.zeros(800, bool)], np.r_[np.zeros(800, bool), np.ones(800, bool)])
        self.assertAlmostEqual(grande["p_valor"], 1.0)

    def test_intervalo_e_confusoes(self):
        inferior, superior = intervalo_95(9_000, 10_000)
        self.assertAlmostEqual(superior - 0.9, 1.96 * math.sqrt(0.9 * 0.1 / 10_000))
        self.assertAlmostEqual(0.9 - inferior, superior - 0.9)
        m = np.diag([50] * 10)
        m[6, 0], m[0, 6], m[4, 2] = 30, 12, 20
        pares = principais_confusoes(m, 2)
        self.assertEqual([(p["real"], p["previsto"], p["quantidade"]) for p in pares],
                         [("Camisa", "Camiseta", 30), ("Casaco", "Pulôver", 20)])


class CarregarModeloTests(unittest.TestCase):
    def test_mesmas_previsoes_que_load_model(self):
        # carregar_modelo remonta a rede com criar_cnn (compatível com Keras < 3.15, como no Colab);
        # os pesos e as previsões têm de ser os mesmos do checkpoint lido pelo load_model.
        import keras
        from src.avaliacao import PASTA_MODELOS, carregar_modelo
        x = np.random.default_rng(0).random((4, 56, 56, 1), dtype=np.float32)
        for t in (28, 56):
            original = keras.models.load_model(Path(PASTA_MODELOS) / f"cnn_{t}.keras")
            entrada = x[:, :t, :t]
            np.testing.assert_allclose(keras.ops.convert_to_numpy(carregar_modelo(t)(entrada, training=False)),
                                       keras.ops.convert_to_numpy(original(entrada, training=False)), atol=1e-6)


class AdaptacaoTests(unittest.TestCase):
    def test_imagem_da_base_passa_sem_alteracao(self):
        imagem = np.zeros((28, 28), np.uint8)
        imagem[5:20, 8:22] = 200
        r = adaptar_imagem(imagem)
        self.assertFalse(r.invertida)
        np.testing.assert_array_equal(r.entrada, imagem)

    def test_foto_com_fundo_claro_vira_peca_clara_centralizada(self):
        for claro in (True, False):
            r = adaptar_imagem(camiseta_em_fundo(claro))
            self.assertEqual(r.invertida, claro)
            self.assertEqual((r.entrada.shape, r.entrada.dtype), ((28, 28), np.uint8))
            # Fundo preto nas bordas, peça clara ocupando o lado maior inteiro.
            self.assertEqual(int(r.entrada[:, :3].max()), 0)
            self.assertGreater(int(r.entrada.max()), 200)
            linhas = np.flatnonzero(r.entrada.max(axis=1) > 50)
            self.assertGreaterEqual(linhas[-1] - linhas[0], 25)
            # Centralizada na horizontal: o centro de massa fica perto da coluna 13,5.
            colunas = np.arange(28)
            centro = (r.entrada.sum(axis=0) * colunas).sum() / r.entrada.sum()
            self.assertLess(abs(centro - 13.5), 1.5)

    def test_inversao_forcada_e_formatos(self):
        foto = camiseta_em_fundo(True)
        self.assertFalse(adaptar_imagem(foto, "nao").invertida)
        self.assertTrue(adaptar_imagem(camiseta_em_fundo(False), "sim").invertida)
        with self.assertRaises(ValueError):
            adaptar_imagem(foto, "talvez")
        bgra = np.dstack([foto, np.full(foto.shape[:2], 255, np.uint8)])
        bgra[:20, :20, 3] = 0  # canto transparente vira branco
        self.assertEqual(int(para_cinza(bgra)[5, 5]), 255)
        self.assertEqual(para_cinza(foto.astype(np.uint16) * 257).dtype, np.uint8)
        self.assertEqual(adaptar_imagem(foto[..., :1]).entrada.shape, (28, 28))

    def test_le_caminho_com_acento(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "peça_João.png"
            ok, png = cv2.imencode(".png", camiseta_em_fundo(True))
            self.assertTrue(ok)
            caminho.write_bytes(png.tobytes())
            self.assertEqual(ler_imagem(caminho).shape, (300, 400, 3))
            # AVIF: a OpenCV não decodifica; a leitura cai no Pillow e devolve BGRA.
            from PIL import Image, features
            if features.check("avif"):
                avif = Path(pasta) / "foto.avif"
                Image.fromarray(cv2.cvtColor(camiseta_em_fundo(True), cv2.COLOR_BGR2RGB)).save(avif)
                lida = ler_imagem(avif)
                self.assertEqual(lida.shape, (300, 400, 4))
                self.assertTrue(adaptar_imagem(lida).invertida)
            with self.assertRaises(FileNotFoundError):
                ler_imagem(Path(pasta) / "nao_existe.jpg")
            vazio = Path(pasta) / "vazio.png"
            vazio.write_bytes(b"")
            with self.assertRaises(ValueError):
                ler_imagem(vazio)


class ClassificacaoTests(unittest.TestCase):
    def test_classifica_nas_duas_resolucoes(self):
        from src.modelo import criar_cnn

        modelos = {t: criar_cnn(t) for t in (28, 56)}
        probs = classificar(adaptar_imagem(camiseta_em_fundo(True)).entrada, modelos)
        self.assertEqual(set(probs), {28, 56})
        for p in probs.values():
            self.assertEqual(p.shape, (10,))
            self.assertAlmostEqual(float(p.sum()), 1, places=4)


if __name__ == "__main__":
    unittest.main()
