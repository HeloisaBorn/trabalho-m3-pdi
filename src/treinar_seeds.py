"""Repete o treino final com outras seeds para medir a variação entre execuções.

Mesma divisão de dados (seed 42 em src/dados.py), mesmos hiperparâmetros e mesmo
protocolo do notebook; só muda a seed do treino (pesos iniciais, ordem dos lotes,
augmentation e dropout). A seed 42 reaproveita os modelos de resultados/modelos/.

Para cada seed e resolução grava em resultados/seeds/seed_<s>/ o histórico, o
config e as predições no teste oficial (predicoes_teste_<t>.npy). Os .keras das
seeds extras são apagados depois da predição: só servem para a estatística, e o
modelo entregue continua sendo o da seed 42. Nenhuma escolha usa o teste.

No fim escreve resultados/seeds/resumo_seeds.csv (uma linha por treino) e
resultados/seeds/comparacao_seeds.json (média, desvio, diferença pareada e
McNemar por seed). Retoma de onde parou: treinos já feitos não são refeitos.

Uso (na raiz do projeto, KERAS_BACKEND=torch): python -m src.treinar_seeds
"""
import csv
import json
import math
from pathlib import Path

import keras
import numpy as np

from src.avaliacao import mcnemar
from src.dados import carregar_fashion_mnist, preparar_conjunto
from src.modelo import criar_cnn, treinar

SEEDS = (42, 43, 44)
TAMANHOS = (28, 56)
PASTA = Path('resultados/seeds')
MODELOS_42 = Path('resultados/modelos')
REGISTRO = 'resultados/registro_treinos.csv'
FILTROS, DROPOUT = (64, 128, 256), 0.3
PARAMS = dict(epocas=50, lote=128, taxa=3e-3, paciencia=8, aumento=True)
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # quantil 97,5% da t de Student (sem scipy no ambiente)


def resumir(valores):
    """Média, desvio padrão amostral e IC 95% (t de Student) de uma lista de números."""
    v = np.asarray(valores, float)
    media = float(v.mean())
    if len(v) < 2:
        return {'media': media, 'desvio': 0.0, 'ic95': [media, media], 'n': len(v)}
    desvio = float(v.std(ddof=1))
    margem = T_975[len(v) - 1] * desvio / math.sqrt(len(v))
    return {'media': media, 'desvio': desvio, 'ic95': [media - margem, media + margem], 'n': len(v)}


def comparar(linhas, predicoes, rotulos_teste):
    """Agrega as execuções: por condição, diferença pareada (56 - 28) por seed e McNemar no teste."""
    por = {(int(l['seed']), int(l['tamanho'])): l for l in linhas}
    seeds = sorted({s for s, _ in por if all((s, t) in por for t in TAMANHOS)})
    saida = {'seeds': seeds, 'condicoes': {}, 'diferenca_56_menos_28': {}, 'mcnemar_teste': {}}
    for t in TAMANHOS:
        saida['condicoes'][str(t)] = {m: resumir([float(por[s, t][m]) for s in seeds])
                                      for m in ('acc_val', 'acc_teste', 'tempo_s')}
    for m in ('acc_val', 'acc_teste'):
        saida['diferenca_56_menos_28'][m] = resumir([float(por[s, 56][m]) - float(por[s, 28][m]) for s in seeds])
    for s in seeds:
        acertos = {t: predicoes[s, t] == rotulos_teste for t in TAMANHOS}
        saida['mcnemar_teste'][str(s)] = mcnemar(acertos[28], acertos[56])  # so_a = só o 28 acerta
    return saida


def main():
    PASTA.mkdir(parents=True, exist_ok=True)
    d = carregar_fashion_mnist()
    y_tr, y_val, y_te = d.treino.rotulos, d.validacao.rotulos, d.teste.rotulos
    linhas, predicoes = [], {}
    for seed in SEEDS:
        pasta = PASTA / f'seed_{seed}'
        pasta.mkdir(exist_ok=True)
        for t in TAMANHOS:
            origem = MODELOS_42 if seed == 42 else pasta
            arq_pred = pasta / f'predicoes_teste_{t}.npy'
            cfg_path = origem / f'cnn_{t}_config.json'
            if not arq_pred.exists():
                if seed != 42:
                    x_tr = preparar_conjunto(d.treino, t).imagens
                    x_val = preparar_conjunto(d.validacao, t).imagens
                    treinar(criar_cnn(t, filtros=FILTROS, dropout=DROPOUT), x_tr, y_tr, x_val, y_val, pasta,
                            seed=seed, **PARAMS, registro=REGISTRO, finalidade=f'variação entre seeds (seed {seed})')
                modelo = keras.saving.load_model(origem / f'cnn_{t}.keras')
                prob = modelo.predict(preparar_conjunto(d.teste, t).imagens, batch_size=512, verbose=0)
                np.save(arq_pred, np.argmax(prob, axis=1).astype(np.int8))
                if seed != 42:
                    (pasta / f'cnn_{t}.keras').unlink()
            cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
            predicoes[seed, t] = np.load(arq_pred)
            linhas.append({'seed': seed, 'tamanho': t, 'acc_val': cfg['acc_val_melhor'],
                           'acc_teste': float(np.mean(predicoes[seed, t] == y_te)),
                           'melhor_epoca': cfg['melhor_epoca'], 'epocas_rodadas': cfg['epocas_rodadas'],
                           'tempo_s': cfg['tempo_s']})
            print(linhas[-1], flush=True)
    with open(PASTA / 'resumo_seeds.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    comp = comparar(linhas, predicoes, y_te)
    (PASTA / 'comparacao_seeds.json').write_text(json.dumps(comp, indent=2), encoding='utf-8')
    print(json.dumps(comp, indent=1))


if __name__ == '__main__':
    main()
