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

## Avaliar no teste e classificar uma imagem

```sh
python -m src.avaliacao --cpu                  # acurácia, McNemar, matrizes de confusão e figuras
python -m src.inferencia foto.jpg --cpu        # qualquer foto, nos modelos 28×28 e 56×56
python -m src.inferencia --teste 42 --cpu      # imagem 42 do teste oficial, com o rótulo real
python -m src.inferencia --camera 0 --cpu      # extra: classificação ao vivo pela webcam
```

A avaliação grava as tabelas em `resultados/avaliacao/` (`metricas.json`, `comparacao.csv`, `metricas_por_classe.csv`, matrizes e predições) e as figuras em `resultados/figuras/`. A inferência abre uma janela com a imagem de entrada, a segmentação da peça, a entrada de cada modelo, a classe prevista com a confiança da predição e a acurácia de teste do modelo, e salva a figura em `resultados/inferencia/`. Use `--modelo 28` ou `--modelo 56` para um só modelo e `--inverter sim|nao` se a detecção automática do fundo errar. Para fotos, use fundo liso e a peça inteira no quadro.

Sem `KERAS_BACKEND` definido e sem TensorFlow instalado, `src/__init__.py` escolhe o PyTorch. Os slides desta frente saem de `python apresentacao/gerar_parte_joao.py`, e os testes de `python -m unittest discover -s tests -v`.
