# Trabalho M3 — classificação de imagens

Born, Gustavo e João Paulo · Processamento de Imagens · Univali

O projeto compara uma CNN treinada com imagens Fashion-MNIST de 28 × 28 e a mesma arquitetura treinada com imagens ampliadas para 56 × 56. Veja o [planejamento](PLANEJAMENTO_M3.md) e a [seção de dados e pré-processamento](relatorio/secao_dados_preprocessamento.md).

## Executar a preparação

```sh
python -m pip install -r requirements.txt
python -m src.demonstrar_dados
```

A primeira execução baixa os arquivos oficiais para `data/fashion-mnist/`. O comando imprime os tamanhos das divisões e gera `resultados/exemplos_upscaling.png`, com um par de treino por classe na ordem de `CLASSES`. A linha de cima mostra as imagens originais com pixels replicados para visualização. A de baixo mostra a bicúbica.

## Integrar com a CNN

```python
from src.dados import carregar_fashion_mnist, preparar_conjunto

dados = carregar_fashion_mnist()
tamanho = 28  # Execute também com 56, para a condição com upscaling.
x_treino, y_treino = preparar_conjunto(dados.treino, tamanho)
x_val, y_val = preparar_conjunto(dados.validacao, tamanho)
```

Prepare uma resolução por vez para reduzir o uso de memória. As imagens chegam em `float32`, com formato `(N, tamanho, tamanho, 1)` e ordem idêntica nas duas condições. Os rótulos vão de 0 a 9. Na avaliação, prepare `dados.teste` pela mesma função. Para a inferência, passe um lote `(1, 28, 28)` em `uint8`, já adaptado ao formato Fashion-MNIST, para `src.preprocessamento.preparar_imagens`.
