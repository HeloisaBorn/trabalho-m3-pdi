"""CNN e treinamento (frente do Gustavo).

Uma única arquitetura para as duas condições (sem e com upscaling): a
GlobalAveragePooling no fim torna o número de parâmetros independente do
tamanho da entrada, então 28x28 e 56x56 usam exatamente a mesma rede.

Convenção de entrada: tensores float32 NxHxWxC já pré-processados (frente da
Born); rótulos inteiros 0..n_classes-1.
"""
import json
import math
import time
from pathlib import Path

import keras
import numpy as np
from keras import layers


def criar_cnn(tamanho, canais=1, n_classes=10, filtros=(32, 64, 128), dropout=0.3, momentum_bn=0.9):
    """Blocos [Conv-BN-ReLU] x2 + MaxPool + Dropout, depois GAP e Dense softmax.

    Duas convoluções 3x3 por bloco veem uma região 5x5 com menos parâmetros que
    uma 5x5 direta. BatchNorm estabiliza o treino; Dropout reduz overfitting.
    momentum_bn só muda nos pilotos que justificam o 0.9 (src/piloto_batchnorm.py).
    """
    entrada = keras.Input((tamanho, tamanho, canais))
    x = entrada
    for f in filtros:
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding='same', use_bias=False)(x)
            # momentum 0.9 (padrão 0.99): as médias móveis usadas na validação
            # convergem em poucas épocas; com 0.99 a val_accuracy ficava ~10% no início.
            x = layers.BatchNormalization(momentum=momentum_bn)(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.GlobalAveragePooling2D()(x)
    saida = layers.Dense(n_classes, activation='softmax')(x)
    return keras.Model(entrada, saida, name=f'cnn_{tamanho}')


def dispositivo():
    """Nome do acelerador usado pelo backend do Keras (para registrar onde treinou)."""
    if keras.backend.backend() == 'torch':
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    if keras.backend.backend() == 'tensorflow':
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        return tf.config.experimental.get_device_details(gpus[0]).get('device_name', 'GPU') if gpus else 'CPU'
    return 'desconhecido'


def aumentar(x, rng, deslocamento=0.07):
    """Data augmentation de um lote NxHxWxC: espelho horizontal e deslocamento inteiro por imagem.

    O deslocamento máximo é relativo ao tamanho (7% = 2 px em 28, 4 px em 56), então
    vale o mesmo nas duas resoluções. A borda que entra é preenchida com 0 (fundo).
    Feito em NumPy, fora do modelo: o RandomTranslation do Keras com backend torch
    levava ~280 ms por lote, e assim os .keras salvos não mudam para a inferência.
    """
    n, h, w = x.shape[:3]
    k = max(1, round(deslocamento * h))
    x = np.where(rng.random(n)[:, None, None, None] < 0.5, x[:, :, ::-1], x)
    dy, dx = rng.integers(-k, k + 1, (2, n))
    linhas = np.arange(h)[None, :] - dy[:, None]
    colunas = np.arange(w)[None, :] - dx[:, None]
    dentro = ((linhas >= 0) & (linhas < h))[:, :, None] & ((colunas >= 0) & (colunas < w))[:, None, :]
    saida = x[np.arange(n)[:, None, None], np.clip(linhas, 0, h - 1)[:, :, None], np.clip(colunas, 0, w - 1)[:, None, :]]
    return np.where(dentro[..., None], saida, 0).astype(x.dtype)


class _LotesAumentados(keras.utils.PyDataset):
    """Lotes de treino embaralhados a cada época, com aumentar() aplicado em cada lote."""

    def __init__(self, x, y, lote, seed):
        super().__init__()
        self.x, self.y, self.lote = x, y, lote
        self.rng = np.random.default_rng(seed)
        self.ordem = self.rng.permutation(len(x))

    def __len__(self):
        return math.ceil(len(self.x) / self.lote)

    def __getitem__(self, i):
        idx = self.ordem[i * self.lote:(i + 1) * self.lote]
        return aumentar(self.x[idx], self.rng), self.y[idx]

    def on_epoch_end(self):
        self.ordem = self.rng.permutation(len(self.x))


def _validar_dados(modelo, x, y, nome):
    forma = tuple(modelo.input_shape[1:])
    if x.ndim != 4 or tuple(x.shape[1:]) != forma:
        raise ValueError(f'{nome}: esperado N x {forma}, recebido {x.shape}.')
    if len(x) != len(y) or len(x) == 0:
        raise ValueError(f'{nome}: imagens ({len(x)}) e rótulos ({len(y)}) devem ter o mesmo tamanho > 0.')
    n_classes = modelo.output_shape[-1]
    if y.min() < 0 or y.max() >= n_classes:
        raise ValueError(f'{nome}: rótulos devem estar em 0..{n_classes - 1}.')


CAMPOS_REGISTRO = ['data_hora', 'finalidade', 'modelo', 'entrada', 'amostras_treino', 'amostras_val',
                   'taxa_inicial', 'dropout', 'lote', 'paciencia', 'seed', 'epocas_max', 'epocas_rodadas',
                   'melhor_epoca', 'acc_val_melhor', 'parametros', 'tempo_s', 'tempo_por_epoca_s',
                   'backend', 'dispositivo', 'origem']


def registrar(config, caminho, finalidade, origem='automático'):
    """Acrescenta uma linha por execução de treino ao CSV de registro (cria o cabeçalho se novo)."""
    import csv
    from datetime import datetime

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    linha = {**config, 'entrada': 'x'.join(map(str, config['entrada'])), 'finalidade': finalidade,
             'origem': origem, 'data_hora': config.get('data_hora') or datetime.now().isoformat(timespec='seconds')}
    with open(caminho, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_REGISTRO, extrasaction='ignore')
        if novo:
            w.writeheader()
        w.writerow(linha)


def treinar(modelo, x_treino, y_treino, x_val, y_val, pasta_saida, epocas=30, lote=128,
            taxa=1e-3, paciencia=5, seed=42, verbose=2, registro=None, finalidade='', aumento=False):
    """Treina com o mesmo protocolo nas duas condições e salva o melhor checkpoint.

    O melhor peso é escolhido pela acurácia de validação (nunca pelo teste).
    aumento=True aplica aumentar() aos lotes de treino; a validação fica intacta.
    Grava em pasta_saida: <nome>.keras, <nome>_historico.csv e <nome>_config.json
    (seed, resolução, hiperparâmetros, tempo, melhor época e dispositivo), como
    combinado no planejamento. Se `registro` for um caminho de CSV, acrescenta
    a execução ao registro de treinos. Devolve o dicionário de configuração.
    """
    _validar_dados(modelo, x_treino, y_treino, 'treino')
    _validar_dados(modelo, x_val, y_val, 'validação')
    keras.utils.set_random_seed(seed)
    pasta = Path(pasta_saida)
    pasta.mkdir(parents=True, exist_ok=True)
    nome = modelo.name
    modelo.compile(optimizer=keras.optimizers.Adam(taxa),
                   loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    callbacks = [
        keras.callbacks.ModelCheckpoint(pasta / f'{nome}.keras', monitor='val_accuracy',
                                        save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=paciencia,
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                                          patience=max(1, paciencia // 2)),
        keras.callbacks.CSVLogger(pasta / f'{nome}_historico.csv'),
    ]
    inicio = time.perf_counter()
    entrada = ((_LotesAumentados(x_treino, y_treino, lote, seed),) if aumento
               else (x_treino, y_treino))
    hist = modelo.fit(*entrada, validation_data=(x_val, y_val), epochs=epocas,
                      callbacks=callbacks, verbose=verbose, **({} if aumento else {'batch_size': lote}))
    acc_val = hist.history['val_accuracy']
    melhor = max(range(len(acc_val)), key=acc_val.__getitem__)
    tempo = time.perf_counter() - inicio
    config = {
        'modelo': nome, 'entrada': list(modelo.input_shape[1:]), 'seed': seed,
        'amostras_treino': len(x_treino), 'amostras_val': len(x_val),
        'epocas_max': epocas, 'epocas_rodadas': len(acc_val), 'melhor_epoca': melhor + 1,
        'acc_val_melhor': float(acc_val[melhor]), 'lote': lote, 'taxa_inicial': taxa,
        'dropout': next((l.rate for l in modelo.layers if isinstance(l, layers.Dropout)), 0.0),
        'paciencia': paciencia, 'parametros': modelo.count_params(), 'aumento': aumento,
        'tempo_s': round(tempo, 1), 'tempo_por_epoca_s': round(tempo / len(acc_val), 2),
        'backend': keras.backend.backend(), 'dispositivo': dispositivo(),
    }
    (pasta / f'{nome}_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    if registro:
        registrar(config, registro, finalidade)
    return config


def plotar_curvas(historicos, caminho=None):
    """Curvas de perda e acurácia (treino tracejado, validação contínua).

    historicos: {rótulo: caminho do CSV do CSVLogger}. Uma cor por modelo, para
    comparar as duas resoluções no mesmo gráfico.
    """
    import csv
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
    for rotulo, arquivo in historicos.items():
        with open(arquivo, newline='', encoding='utf-8') as f:
            linhas = list(csv.DictReader(f))
        ep = [int(l['epoch']) + 1 for l in linhas]
        for ax, met in zip(eixos, ('loss', 'accuracy')):
            cor = ax.plot(ep, [float(l[f'val_{met}']) for l in linhas], label=f'{rotulo} (val)')[0].get_color()
            ax.plot(ep, [float(l[met]) for l in linhas], '--', color=cor, label=f'{rotulo} (treino)')
    for ax, titulo in zip(eixos, ('Perda', 'Acurácia')):
        ax.set_title(titulo); ax.set_xlabel('Época'); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    if caminho:
        fig.savefig(caminho, dpi=150)
    return fig
