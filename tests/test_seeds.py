"""Confere a estatística entre seeds (src/treinar_seeds.py) com números feitos à mão.

Uso (na raiz do projeto): python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from src.treinar_seeds import comparar, resumir


class SeedsTests(unittest.TestCase):
    def test_resumir(self):
        r = resumir([1.0, 2.0, 3.0])
        self.assertAlmostEqual(r['media'], 2.0)
        self.assertAlmostEqual(r['desvio'], 1.0)
        self.assertAlmostEqual(r['ic95'][1] - 2.0, 4.303 / np.sqrt(3))  # t(2) * desvio / raiz(n)
        self.assertEqual(resumir([5.0])['ic95'], [5.0, 5.0])

    def test_comparar_pareia_por_seed(self):
        y = np.array([0, 1, 2, 3])
        linhas = [{'seed': s, 'tamanho': t, 'acc_val': v, 'acc_teste': v, 'tempo_s': 1}
                  for s, t, v in [(1, 28, 0.90), (1, 56, 0.92), (2, 28, 0.80), (2, 56, 0.81), (3, 28, 0.85)]]
        pred = {(1, 28): np.array([0, 1, 0, 0]), (1, 56): np.array([0, 1, 2, 0]),
                (2, 28): y, (2, 56): y}
        c = comparar(linhas, pred, y)
        self.assertEqual(c['seeds'], [1, 2])  # a seed 3 não tem as duas resoluções
        self.assertAlmostEqual(c['diferenca_56_menos_28']['acc_val']['media'], 0.015)
        self.assertEqual((c['mcnemar_teste']['1']['so_a'], c['mcnemar_teste']['1']['so_b']), (0, 1))


if __name__ == '__main__':
    unittest.main()
