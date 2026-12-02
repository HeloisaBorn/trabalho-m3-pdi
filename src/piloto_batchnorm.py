"""Pilotos que justificam o momentum 0.9 no BatchNorm (relatório e slide de apoio).

Treina a mesma CNN em 28x28 com momentum 0.99 (padrão do Keras) e 0.9, num
subconjunto de 10.800 imagens de treino e 1.200 de validação, por 6 épocas, e
guarda os históricos por época em resultados/pilotos/momentum_<m>/ (sem os
checkpoints, que não são usados). Cada execução entra no registro de treinos.

Uso (na raiz do projeto, KERAS_BACKEND=torch): python -m src.piloto_batchnorm
"""
import tempfile
import shutil
from pathlib import Path

from src.dados import carregar_fashion_mnist
from src.modelo import criar_cnn, treinar
from src.preprocessamento import preparar_imagens

SEED = 42
N_TREINO, N_VAL, EPOCAS = 10_800, 1_200, 6


def main():
    # Mesma divisão do notebook (src/dados.py); o piloto usa o início do treino e da validação.
    d = carregar_fashion_mnist()
    x_tr, y_tr = preparar_imagens(d.treino.imagens[:N_TREINO], 28), d.treino.rotulos[:N_TREINO]
    x_val, y_val = preparar_imagens(d.validacao.imagens[:N_VAL], 28), d.validacao.rotulos[:N_VAL]
    for momentum in (0.99, 0.9):
        destino = Path('resultados/pilotos') / f'momentum_{momentum}'
        destino.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = treinar(criar_cnn(28, dropout=0.3, momentum_bn=momentum), x_tr, y_tr, x_val, y_val, tmp,
                          epocas=EPOCAS, lote=128, taxa=1e-3, paciencia=5, seed=SEED,
                          registro='resultados/registro_treinos.csv',
                          finalidade=f'piloto BatchNorm momentum {str(momentum).replace(".", ",")}: histórico em {destino.as_posix()}')
            for arquivo in ('cnn_28_historico.csv', 'cnn_28_config.json'):
                shutil.copy(Path(tmp) / arquivo, destino / arquivo)
        print(momentum, cfg['acc_val_melhor'], cfg['dispositivo'])


if __name__ == '__main__':
    main()
