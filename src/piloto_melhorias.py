"""Piloto para subir a acurácia: compara variantes da CNN em 28x28, só pela validação.

Variantes (taxa 0,003 e dropout 0,2 da busca em grade, até 40 épocas, paciência 8):
  atual           - rede final atual (32-64-128 filtros, sem augmentation)
  aumento         - mesma rede com espelho horizontal e deslocamento no treino
  aumento_larga   - augmentation e 64-128-256 filtros
Históricos e configs ficam em resultados/pilotos/melhorias/<variante>/; cada
execução entra no registro de treinos. O teste oficial não é usado.

Uso (na raiz do projeto, KERAS_BACKEND=torch): python -m src.piloto_melhorias [variante ...]
"""
import shutil
import sys
import tempfile
from pathlib import Path

from src.dados import carregar_fashion_mnist, preparar_conjunto
from src.modelo import criar_cnn, treinar

# nome: (argumentos de criar_cnn, augmentation no treino)
VARIANTES = {
    'atual': ({}, False),
    'aumento': ({}, True),
    'aumento_larga': ({'filtros': (64, 128, 256)}, True),
}


def main(nomes):
    d = carregar_fashion_mnist()
    x_tr, y_tr = preparar_conjunto(d.treino, 28)
    x_val, y_val = preparar_conjunto(d.validacao, 28)
    for nome in nomes:
        destino = Path('resultados/pilotos/melhorias') / nome
        destino.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            rede, aumento = VARIANTES[nome]
            cfg = treinar(criar_cnn(28, dropout=0.2, **rede), x_tr, y_tr, x_val, y_val, tmp, aumento=aumento,
                          epocas=40, lote=128, taxa=3e-3, paciencia=8, seed=42, verbose=2,
                          registro='resultados/registro_treinos.csv',
                          finalidade=f'piloto de melhorias ({nome}): histórico em {destino.as_posix()}')
            for arquivo in ('cnn_28_historico.csv', 'cnn_28_config.json'):
                shutil.copy(Path(tmp) / arquivo, destino / arquivo)
        print(f'>>> {nome}: val {cfg["acc_val_melhor"]:.4f} na época {cfg["melhor_epoca"]}, '
              f'{cfg["parametros"]} parâmetros, {cfg["tempo_s"]} s', flush=True)


if __name__ == '__main__':
    nomes = sys.argv[1:] or list(VARIANTES)
    desconhecidas = set(nomes) - set(VARIANTES)
    if desconhecidas:
        sys.exit(f'Variantes desconhecidas: {sorted(desconhecidas)}. Opções: {list(VARIANTES)}')
    main(nomes)
