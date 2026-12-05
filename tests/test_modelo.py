"""Confere a CNN e o protocolo de treino em dados sintéticos pequenos.

Uso (na raiz do projeto): python -m unittest discover -s tests -v
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import keras
import numpy as np

from src.modelo import aumentar, criar_cnn, plotar_curvas, treinar


class ModeloTests(unittest.TestCase):
    def test_mesma_rede_nas_duas_resolucoes(self):
        # Comparação justa: o upscaling não pode mudar a capacidade da rede.
        self.assertEqual(criar_cnn(28).count_params(), criar_cnn(56).count_params())

    def test_momentum_do_batchnorm(self):
        # 0.9 é o valor do modelo final; os pilotos usam o mesmo construtor com 0.99.
        for m in (0.9, 0.99):
            bns = [l for l in criar_cnn(28, momentum_bn=m).layers if isinstance(l, keras.layers.BatchNormalization)]
            self.assertEqual(len(bns), 6)
            self.assertTrue(all(l.momentum == m for l in bns))

    def test_aumento_espelha_e_desloca_sem_perder_o_objeto(self):
        # Um pixel aceso longe da borda: depois do augmentation continua um só pixel,
        # a no máximo 2 px (7% de 28) do original ou do seu espelho.
        for t, k in ((28, 2), (56, 4)):
            x = np.zeros((200, t, t, 1), 'float32')
            x[:, 10, 8] = 1
            y = aumentar(x, np.random.default_rng(0))
            self.assertEqual((y.shape, y.dtype), (x.shape, x.dtype))
            np.testing.assert_array_equal(y.sum(axis=(1, 2, 3)), 1)
            lin, col = np.nonzero(y[..., 0])[1:]
            self.assertTrue(np.all(np.abs(lin - 10) <= k))
            dist = np.minimum(np.abs(col - 8), np.abs(col - (t - 1 - 8)))
            self.assertTrue(np.all(dist <= k))
            self.assertTrue(np.any(np.abs(col - 8) > k))  # algumas imagens foram espelhadas
            self.assertGreater(len(set(zip(lin, col))), 2 * k)  # deslocamentos variados

    def test_treino_com_aumento(self):
        x, y = np.random.rand(40, 28, 28, 1).astype('float32'), np.arange(40) % 10
        with tempfile.TemporaryDirectory() as pasta:
            cfg = treinar(criar_cnn(28), x, y, x, y, pasta, epocas=1, lote=16, verbose=0, aumento=True)
            self.assertTrue(cfg['aumento'])
            self.assertTrue((Path(pasta) / 'cnn_28.keras').exists())

    def test_saida_e_distribuicao(self):
        for t in (28, 56):
            p = np.asarray(criar_cnn(t).predict(np.random.rand(3, t, t, 1).astype('float32'), verbose=0))
            self.assertEqual(p.shape, (3, 10))
            np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)

    def test_rejeita_dados_incompativeis(self):
        m = criar_cnn(28)
        x, y = np.zeros((4, 28, 28, 1), 'float32'), np.zeros(4, int)
        casos = [(np.zeros((4, 56, 56, 1), 'float32'), y),   # resolução errada para a rede
                 (x, np.zeros(3, int)),                        # imagens e rótulos desalinhados
                 (x, np.full(4, 10))]                          # rótulo fora de 0..9
        for xi, yi in casos:
            with self.assertRaises(ValueError), tempfile.TemporaryDirectory() as pasta:
                treinar(m, xi, yi, x, y, pasta, epocas=1)

    def test_aprende_e_salva_checkpoint(self):
        # Classe 0 = listras verticais, classe 1 = horizontais, com ruído: separável
        # só pela forma (o brilho médio é igual, então o BatchNorm não "entrega" a resposta).
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1], 64)
        listras = (np.arange(28) // 2 % 2).astype('float32')
        padroes = np.stack([np.tile(listras, (28, 1)), np.tile(listras[:, None], (1, 28))])
        x = (0.7 * padroes[y] + 0.3 * rng.random((128, 28, 28)))[..., None].astype('float32')
        with tempfile.TemporaryDirectory() as pasta:
            # lote 8 = 16 passos/época: o BatchNorm precisa de dezenas de passos para
            # suas médias móveis (usadas na validação) acompanharem o treino.
            reg = Path(pasta) / 'registro.csv'
            cfg = treinar(criar_cnn(28, n_classes=2), x, y, x, y, pasta, epocas=8, lote=8, paciencia=8,
                          registro=reg, finalidade='teste')
            with open(reg, encoding='utf-8') as f:
                linhas = list(csv.DictReader(f))
            self.assertEqual(len(linhas), 1)
            self.assertEqual((linhas[0]['finalidade'], linhas[0]['entrada']), ('teste', '28x28x1'))
            self.assertGreater(float(linhas[0]['tempo_s']), 0)
            self.assertGreaterEqual(cfg['acc_val_melhor'], 0.9)
            salvo = json.loads((Path(pasta) / 'cnn_28_config.json').read_text(encoding='utf-8'))
            self.assertEqual(salvo['entrada'], [28, 28, 1])
            self.assertEqual(salvo['dropout'], 0.3)
            modelo = keras.models.load_model(Path(pasta) / 'cnn_28.keras')
            self.assertGreaterEqual(modelo.evaluate(x, y, verbose=0)[1], 0.9)
            plotar_curvas({'28': Path(pasta) / 'cnn_28_historico.csv'}, Path(pasta) / 'c.png')
            self.assertTrue((Path(pasta) / 'c.png').exists())


if __name__ == '__main__':
    unittest.main()
