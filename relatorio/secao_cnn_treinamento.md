<!-- Rascunho da frente do Gustavo para o relatório M3. A numeração é provisória e o João Paulo ajusta na consolidação.
     Fontes dos números: resultados/modelos/*_config.json e *_historico.csv, resultados/busca_hiperparametros.csv
     e resultados/registro_treinos.csv. Os dados de src/dados.py (Born) foram conferidos em 02/12: são idênticos,
     bit a bit, aos usados nos treinos. Se o pré-processamento mudar, é preciso retreinar
     (notebooks/treino_cnn.ipynb) e atualizar esta seção. -->

### 2.3 Arquitetura da CNN e treinamento — Gustavo

**Objetivo do desenho.** O enunciado pede que se compare o modelo com e sem upscaling. Para que a diferença de acurácia venha apenas da resolução da entrada, as duas condições usam a mesma arquitetura, o mesmo número de parâmetros, os mesmos hiperparâmetros e o mesmo protocolo de treino. A rede termina em *Global Average Pooling* (GAP), que calcula a média de cada mapa de ativação final, qualquer que seja o tamanho do mapa. Assim, a camada densa recebe sempre um vetor de 128 posições, e a rede tem 289.066 parâmetros tanto em 28 × 28 quanto em 56 × 56. Com uma camada `Flatten`, a camada densa ganharia mais pesos à medida que a imagem cresce, e a comparação misturaria resolução com capacidade do modelo.

**Arquitetura.** A entrada é uma imagem em tons de cinza de $H \times W \times 1$. Em seguida vêm três blocos, com 32, 64 e 128 filtros. Cada bloco aplica duas vezes a sequência convolução 3 × 3 (*padding* `same`, sem viés), *Batch Normalization* e ReLU. Depois vêm *max pooling* 2 × 2 e *dropout*.

Duas convoluções 3 × 3 em sequência cobrem uma região 5 × 5 com 18 pesos por canal, contra 25 de um núcleo 5 × 5, e ainda acrescentam uma não linearidade intermediária. O viés das convoluções é omitido porque o *Batch Normalization* seguinte já aprende um deslocamento. Depois do GAP, uma camada densa com *softmax* produz as probabilidades das 10 classes. Os mapas finais têm 3 × 3 na entrada de 28 × 28 e 7 × 7 na de 56 × 56. Como os núcleos têm o mesmo tamanho nas duas, na imagem ampliada cada filtro cobre uma parte menor da peça de roupa.

O *Batch Normalization* usa momentum 0,9 em vez do padrão 0,99. No piloto, com 10.800 imagens de treino, 1.200 de validação e 6 épocas, o padrão levou a acurácia de treino a 87,4%, enquanto a de validação ficou entre 10% e 16% nas três primeiras épocas. A validação usa médias móveis acumuladas durante o treino, e com momentum 0,99 essas médias levam centenas de passos para acompanhar os pesos. Esse atraso também fez o `ReduceLROnPlateau` reduzir a taxa de aprendizado na 4ª época por causa de uma alta de perda que não era real. Com 0,9, a validação acompanhou o treino desde a primeira época: 76,8% contra 10,8%, no mesmo subconjunto. Os históricos por época estão em `resultados/pilotos/` e são gerados por `python -m src.piloto_batchnorm`.

**Dados de treino e validação.** O conjunto de teste oficial do Fashion-MNIST (10.000 imagens) não é usado nesta etapa. Do treino oficial (60.000 imagens), 10% (6.000) foram separados para validação por uma permutação com seed 42, e os índices são os mesmos nas duas condições. As intensidades são normalizadas para [0, 1]. Na condição com upscaling, cada imagem é ampliada de 28 × 28 para 56 × 56 com interpolação bicúbica da OpenCV (`cv2.INTER_CUBIC`), e os valores que a interpolação leva para fora de [0, 1] entram na rede sem corte. Os dados vêm das funções `carregar_fashion_mnist` e `preparar_conjunto` (`src/dados.py`). O pré-processamento é descrito na seção 2.2.

**Busca de hiperparâmetros.** A taxa de aprendizado inicial e o *dropout* foram escolhidos por busca em grade 3 × 3: taxa em {0,003; 0,001; 0,0003} e *dropout* em {0,2; 0,3; 0,4}. Cada combinação foi treinada em 28 × 28 por até 15 épocas, com o protocolo descrito a seguir. O critério de escolha foi a maior acurácia de validação; o teste não participou.

A busca foi feita só em 28 × 28 porque custa menos da metade do tempo, e a configuração escolhida foi aplicada às duas resoluções. Ajustar cada resolução separadamente daria a uma delas a vantagem de uma busca própria. A combinação vencedora foi taxa 0,003 com *dropout* 0,2, com 94,37% de validação.

A taxa teve mais efeito que o *dropout*. Mesmo assim, as diferenças entre as melhores combinações são de poucos décimos, comparáveis ao ruído de uma única seed:
- com 0,0003, as acurácias ficaram entre 92,17% e 93,30%;
- com 0,001 e 0,003, ficaram entre 93,85% e 94,37%;
- em cada taxa, o *dropout* 0,2 foi o melhor ou ficou a 0,17 ponto do melhor.

O resultado completo está em `resultados/busca_hiperparametros.csv` e na figura `resultados/figuras/busca_hiperparametros.png`.

**Protocolo.** A perda é a entropia cruzada categórica, minimizada pelo Adam, com lotes de 128 imagens e no máximo 30 épocas. Três *callbacks* monitoram a validação:
- `ModelCheckpoint` salva os pesos da época com maior acurácia de validação;
- `EarlyStopping` (paciência 5) interrompe o treino quando essa acurácia para de melhorar;
- `ReduceLROnPlateau` divide a taxa por 2 após 2 épocas sem queda da perda de validação.

A escolha dos pesos nunca usa o teste. `keras.utils.set_random_seed(42)` fixa as seeds do Python, do NumPy e do *backend*. Antes de treinar, a função valida as entradas: formato compatível com a rede, mesmo número de imagens e rótulos, e rótulos entre 0 e 9. Cada execução grava em `resultados/modelos/`:
- o checkpoint (`.keras`);
- o histórico por época (CSV);
- um JSON com seed, resolução, hiperparâmetros, número de amostras, melhor época, acurácia de validação, tempo total e por época, e o dispositivo usado.

**Ambiente.** O treino foi feito na GPU NVIDIA GeForce RTX 4060 (8 GB), com Keras 3.15.1 sobre PyTorch 2.15.0 (CUDA 13.2) e Python 3.14.5. O mesmo notebook (`notebooks/treino_cnn.ipynb`) roda no Google Colab, onde o Keras usa o TensorFlow. O formato `.keras` não depende do *backend*, então os modelos podem ser carregados em CPU na inferência.

**Registro dos treinos.** Cada execução de treino com dados reais acrescenta uma linha a `resultados/registro_treinos.csv`, com data, finalidade, hiperparâmetros, épocas, acurácia de validação, tempo e dispositivo. As execuções feitas antes do registro automático foram reconstruídas a partir dos arquivos de resultado e marcadas como tal. No total, a rede foi treinada 19 vezes, somando 276 épocas e cerca de 58 minutos de treino, dos quais 56 em GPU.

| Etapa | Execuções | Épocas | Tempo de treino | Dispositivo |
|---|---|---|---|---|
| Pilotos (subconjuntos, diagnóstico do *Batch Normalization*) | 4 | 16 | 106 s* | CPU |
| Pilotos do *Batch Normalization* repetidos com histórico salvo | 2 | 12 | 30 s | RTX 4060 |
| Primeira versão final (taxa 0,001, *dropout* 0,3, sem busca) | 2 | 60 | 1.019 s | RTX 4060 |
| Busca de hiperparâmetros | 9 | 135 | 1.400 s | RTX 4060 |
| Versão final (hiperparâmetros da busca) | 2 | 53 | 935 s | RTX 4060 |
| **Total** | **19** | **276** | **3.490 s*** | |

\* Duas execuções piloto não tiveram o tempo medido. Os treinos sintéticos dos testes unitários não entram na conta.

**Verificação.** O arquivo `src/modelo.py` é verificado por 4 testes (`tests/test_modelo.py`):
- confirma que as duas resoluções têm o mesmo número de parâmetros;
- confirma que a saída é uma distribuição de probabilidade (soma 1 por imagem);
- confirma que entradas incompatíveis são rejeitadas: resolução errada, imagens e rótulos de tamanhos diferentes e rótulo fora da faixa;
- treina a rede num problema sintético de duas classes (listras verticais × horizontais com ruído e mesmo brilho médio). O teste exige pelo menos 90% de acerto, recarrega o checkpoint salvo para conferir o mesmo resultado e verifica a linha gravada no registro.

Depois do treino final, os dois checkpoints foram recarregados e reproduziram exatamente a acurácia de validação registrada.

### 3.x Código — CNN

O núcleo da arquitetura em `src/modelo.py`:

```python
entrada = keras.Input((tamanho, tamanho, canais))
x = entrada
for f in filtros:                       # (32, 64, 128)
    for _ in range(2):
        x = layers.Conv2D(f, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(dropout)(x)
x = layers.GlobalAveragePooling2D()(x)  # mesmo vetor de 128 para 28x28 e 56x56
saida = layers.Dense(n_classes, activation='softmax')(x)
```

### 4.x Resultados do treinamento

| Condição | Entrada | Parâmetros | Épocas rodadas | Melhor época | Acurácia de treino* | Acurácia de validação | Tempo total | Tempo por época |
|---|---|---|---|---|---|---|---|---|
| Sem upscaling | 28 × 28 | 289.066 | 23 | 18 | 97,46% | **94,80%** | 236 s | 10,3 s |
| Com upscaling (bicúbica) | 56 × 56 | 289.066 | 30 | 27 | 97,81% | **94,77%** | 699 s | 23,3 s |

\* Média do modo de treino, com *dropout* ativo, na melhor época. Hiperparâmetros: taxa 0,003 e *dropout* 0,2 nas duas condições.

As curvas de aprendizagem estão em `resultados/figuras/curvas_treino.png`, e as duas condições se comportam de forma muito parecida. A perda cai rapidamente nas primeiras 5 épocas. A acurácia de validação passa de 90% na 4ª época em 28 × 28 e na 5ª em 56 × 56. A taxa de aprendizado foi reduzida 6 vezes em 28 × 28 e 7 vezes em 56 × 56.

O *early stopping* encerrou o treino de 28 × 28 na 23ª época, 5 épocas depois do melhor resultado. O de 56 × 56 foi até o limite de 30, mas nas últimas 10 épocas a validação variou menos de 0,5 ponto, então um limite maior não deve mudar as conclusões.

Com *dropout* 0,2, o sobreajuste ficou maior que na primeira versão (*dropout* 0,3). No fim, a acurácia de treino passa de 97,5% enquanto a de validação fica em 94,8%, uma distância de cerca de 3 pontos, e a perda de validação estabiliza perto de 0,16. Como os pesos salvos são os da melhor época de validação, o sobreajuste das épocas seguintes não chega ao modelo entregue.

Na validação, as duas condições ficaram **empatadas**: 94,80% sem upscaling e 94,77% com upscaling bicúbico. São 0,03 ponto percentual, ou 2 imagens em 6.000. O erro padrão de uma acurácia de 95% em 6.000 amostras é de cerca de 0,28 ponto, e cada condição teve uma única seed.

Esse resultado é esperado. A interpolação bicúbica estima os novos pixels a partir dos vizinhos e não acrescenta informação à imagem. Com a mesma arquitetura, cada filtro passa a cobrir uma parte menor da imagem.

O custo, por outro lado, é claro. Cada época em 56 × 56 levou 2,3 vezes mais tempo, já que cada imagem tem 4 vezes mais pixels. Somando o fim antecipado do treino de 28 × 28, o tempo total ficou 3,0 vezes maior. A acurácia no conjunto de teste e a análise por classe estão na seção de avaliação.

A primeira versão final, treinada sem a busca (taxa 0,001 e *dropout* 0,3), havia obtido 94,90% em 28 × 28 e 94,40% em 56 × 56. Com os hiperparâmetros da busca, a condição de 56 × 56 subiu 0,37 ponto e a de 28 × 28 variou −0,10 ponto. As duas diferenças ficam abaixo do erro padrão da diferença entre duas acurácias, de cerca de 0,4 ponto. Em 28 × 28, a taxa maior convergiu antes e o treino terminou em 236 s, contra 313 s.

**Limitações.**
- Houve uma única execução por condição, sem média entre seeds.
- A busca usou no máximo 15 épocas, e 4 das 9 combinações, entre elas as três com taxa 0,003, tiveram a melhor época justamente na última. Esse limite favorece taxas de aprendizado maiores, que convergem mais rápido, então a escolha pode não ser a melhor para 30 épocas.
- A busca foi feita só em 28 × 28.
- O upscaling avaliado foi apenas o bicúbico. Uma técnica de super-resolução aprendida, como os modelos do módulo `dnn_superres` da OpenCV citados no enunciado, poderia levar a um resultado diferente.
