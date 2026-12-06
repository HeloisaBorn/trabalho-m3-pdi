<!-- Rascunho da frente do Gustavo para o relatório M3. A numeração é provisória e o João Paulo ajusta na consolidação.
     Fontes dos números: resultados/modelos/*_config.json e *_historico.csv, resultados/busca_hiperparametros.csv,
     resultados/pilotos/ e resultados/registro_treinos.csv. Os dados de src/dados.py (Born) foram conferidos em 02/12:
     são idênticos, bit a bit, aos usados nos treinos. Se o pré-processamento mudar, é preciso retreinar
     (notebooks/treino_cnn.ipynb) e atualizar esta seção. -->

### 2.3 Arquitetura da CNN e treinamento — Gustavo

**Objetivo do desenho.** O enunciado pede que se compare o modelo com e sem upscaling. Para que a diferença de acurácia venha apenas da resolução da entrada, as duas condições usam a mesma arquitetura, o mesmo número de parâmetros, os mesmos hiperparâmetros e o mesmo protocolo de treino. A rede termina em *Global Average Pooling* (GAP), que calcula a média de cada mapa de ativação final, qualquer que seja o tamanho do mapa. Assim, a camada densa recebe sempre um vetor de 256 posições, e a rede tem 1.149.514 parâmetros tanto em 28 × 28 quanto em 56 × 56. Com uma camada `Flatten`, a camada densa ganharia mais pesos à medida que a imagem cresce, e a comparação misturaria resolução com capacidade do modelo.

**Arquitetura.** A entrada é uma imagem em tons de cinza de $H \times W \times 1$. Em seguida vêm três blocos, com 64, 128 e 256 filtros. Cada bloco aplica duas vezes a sequência convolução 3 × 3 (*padding* `same`, sem viés), *Batch Normalization* e ReLU. Depois vêm *max pooling* 2 × 2 e *dropout*.

Duas convoluções 3 × 3 em sequência cobrem uma região 5 × 5 com 18 pesos por canal, contra 25 de um núcleo 5 × 5, e ainda acrescentam uma não linearidade intermediária. O viés das convoluções é omitido porque o *Batch Normalization* seguinte já aprende um deslocamento. Depois do GAP, uma camada densa com *softmax* produz as probabilidades das 10 classes. Os mapas finais têm 3 × 3 na entrada de 28 × 28 e 7 × 7 na de 56 × 56. Como os núcleos têm o mesmo tamanho nas duas, na imagem ampliada cada filtro cobre uma parte menor da peça de roupa.

A primeira versão da rede tinha metade dos filtros (32, 64 e 128) e 289.066 parâmetros. A largura atual e o *data augmentation* vieram de um piloto decidido pela validação, descrito em "Melhorias a partir da primeira versão".

O *Batch Normalization* usa momentum 0,9 em vez do padrão 0,99. No piloto, com 10.800 imagens de treino, 1.200 de validação e 6 épocas, o padrão levou a acurácia de treino a 87,4%, enquanto a de validação ficou entre 10% e 16% nas três primeiras épocas. A validação usa médias móveis acumuladas durante o treino, e com momentum 0,99 essas médias levam centenas de passos para acompanhar os pesos. Esse atraso também fez o `ReduceLROnPlateau` reduzir a taxa de aprendizado na 4ª época por causa de uma alta de perda que não era real. Com 0,9, a validação acompanhou o treino desde a primeira época: 76,8% contra 10,8%, no mesmo subconjunto. Os históricos por época estão em `resultados/pilotos/` e são gerados por `python -m src.piloto_batchnorm`.

**Dados de treino e validação.** O conjunto de teste oficial do Fashion-MNIST (10.000 imagens) não é usado nesta etapa. Do treino oficial (60.000 imagens), 10% (6.000) foram separados para validação por uma permutação com seed 42, e os índices são os mesmos nas duas condições. As intensidades são normalizadas para [0, 1]. Na condição com upscaling, cada imagem é ampliada de 28 × 28 para 56 × 56 com interpolação bicúbica da OpenCV (`cv2.INTER_CUBIC`), e os valores que a interpolação leva para fora de [0, 1] entram na rede sem corte. Os dados vêm das funções `carregar_fashion_mnist` e `preparar_conjunto` (`src/dados.py`). O pré-processamento é descrito na seção 2.2.

**Data augmentation.** Durante o treino, cada lote passa por duas transformações aleatórias, sorteadas imagem a imagem:
- espelho horizontal, com probabilidade 1/2;
- deslocamento inteiro de até 7% do lado da imagem em cada eixo, ou seja, até 2 pixels em 28 × 28 e até 4 pixels em 56 × 56. A borda que entra é preenchida com 0, a cor do fundo.

Como o deslocamento é proporcional ao tamanho, as duas condições recebem a mesma transformação. A validação e o teste não passam por *augmentation*. A função `aumentar` (`src/modelo.py`) aplica as transformações em NumPy, fora do modelo. A camada `RandomTranslation` do Keras levava cerca de 280 ms por lote com o *backend* PyTorch, contra 3,5 ms da versão em NumPy em 56 × 56. Além disso, os arquivos `.keras` continuam sendo uma CNN comum, e a avaliação e a inferência não mudam.

**Busca de hiperparâmetros.** A taxa de aprendizado inicial e o *dropout* foram escolhidos por busca em grade 3 × 3: taxa em {0,003; 0,001; 0,0003} e *dropout* em {0,2; 0,3; 0,4}. Cada combinação foi treinada em 28 × 28 por até 15 épocas, já com a rede final e o *augmentation*, e com o protocolo descrito a seguir. O critério de escolha foi a maior acurácia de validação; o teste não participou.

A busca foi feita só em 28 × 28 porque custa menos de um terço do tempo, e a configuração escolhida foi aplicada às duas resoluções. Ajustar cada resolução separadamente daria a uma delas a vantagem de uma busca própria. A combinação vencedora foi taxa 0,003 com *dropout* 0,3, com 94,17% de validação.

As diferenças entre as melhores combinações são de poucos décimos, comparáveis ao ruído de uma única seed:
- com 0,003, as acurácias ficaram entre 93,47% e 94,17%;
- com 0,001, entre 93,35% e 94,13%;
- com 0,0003, entre 92,47% e 93,78%;
- com 0,001 e 0,0003, o *dropout* 0,2 foi o melhor; com 0,003, o 0,3.

O resultado completo está em `resultados/busca_hiperparametros.csv` e na figura `resultados/figuras/busca_hiperparametros.png`.

**Protocolo.** A perda é a entropia cruzada categórica, minimizada pelo Adam, com lotes de 128 imagens e no máximo 50 épocas. Três *callbacks* monitoram a validação:
- `ModelCheckpoint` salva os pesos da época com maior acurácia de validação;
- `EarlyStopping` (paciência 8) interrompe o treino quando essa acurácia para de melhorar;
- `ReduceLROnPlateau` divide a taxa por 2 após 4 épocas sem queda da perda de validação.

O limite de épocas e a paciência são maiores que na primeira versão (30 e 5) porque, com *augmentation*, a rede leva mais épocas para estabilizar.

A escolha dos pesos nunca usa o teste. `keras.utils.set_random_seed(42)` fixa as seeds do Python, do NumPy e do *backend*, e o *augmentation* usa um gerador próprio com a mesma seed. Antes de treinar, a função valida as entradas: formato compatível com a rede, mesmo número de imagens e rótulos, e rótulos entre 0 e 9. Cada execução grava em `resultados/modelos/`:
- o checkpoint (`.keras`);
- o histórico por época (CSV);
- um JSON com seed, resolução, hiperparâmetros, uso de *augmentation*, número de amostras, melhor época, acurácia de validação, tempo total e por época, e o dispositivo usado.

**Ambiente.** O treino foi feito na GPU NVIDIA GeForce RTX 4060 (8 GB), com Keras 3.15.1 sobre PyTorch 2.15.0 (CUDA 13.2) e Python 3.14.5. O mesmo notebook (`notebooks/treino_cnn.ipynb`) roda no Google Colab, onde o Keras usa o TensorFlow. O formato `.keras` não depende do *backend*, então os modelos podem ser carregados em CPU na inferência.

**Registro dos treinos.** Cada execução de treino com dados reais acrescenta uma linha a `resultados/registro_treinos.csv`, com data, finalidade, hiperparâmetros, épocas, acurácia de validação, tempo e dispositivo. As execuções feitas antes do registro automático foram reconstruídas a partir dos arquivos de resultado e marcadas como tal. No total, a rede foi treinada 37 vezes, somando 772 épocas e cerca de 4 h 17 min de treino, quase todo em GPU.

| Etapa | Execuções | Épocas | Tempo de treino | Dispositivo |
|---|---|---|---|---|
| Pilotos (subconjuntos, diagnóstico do *Batch Normalization*) | 4 | 16 | 106 s* | CPU |
| Pilotos do *Batch Normalization* repetidos com histórico salvo | 2 | 12 | 30 s | RTX 4060 |
| Primeira versão final (rede 32-64-128, taxa 0,001, *dropout* 0,3, sem busca) | 2 | 60 | 1.019 s | RTX 4060 |
| Busca de hiperparâmetros (rede 32-64-128) | 9 | 135 | 1.400 s | RTX 4060 |
| Segunda versão final (rede 32-64-128, hiperparâmetros da busca) | 2 | 53 | 935 s | RTX 4060 |
| Piloto de melhorias (*augmentation* e largura) | 3 | 112 | 1.452 s | RTX 4060 |
| Busca de hiperparâmetros (rede final, com *augmentation*) | 9 | 135 | 2.233 s | RTX 4060 |
| **Versão final (rede 64-128-256, com *augmentation*)** | 2 | 100 | 3.356 s | RTX 4060 |
| Variação entre seeds (seeds 43 e 44, rede final) | 4 | 149 | 4.910 s | RTX 4060 |
| **Total** | **37** | **772** | **15.441 s*** | |

\* Duas execuções piloto não tiveram o tempo medido. Os treinos sintéticos dos testes unitários não entram na conta.

**Verificação.** O arquivo `src/modelo.py` é verificado por 7 testes (`tests/test_modelo.py`):
- confirma que as duas resoluções têm o mesmo número de parâmetros;
- confirma o momentum das 6 camadas de *Batch Normalization*;
- confirma que a saída é uma distribuição de probabilidade (soma 1 por imagem);
- confirma que entradas incompatíveis são rejeitadas: resolução errada, imagens e rótulos de tamanhos diferentes e rótulo fora da faixa;
- confere o *augmentation* com um pixel aceso: o pixel nunca some, fica a no máximo 2 pixels (28 × 28) ou 4 pixels (56 × 56) da posição original ou espelhada, e as imagens recebem espelhos e deslocamentos variados;
- roda um treino com *augmentation* e confere o checkpoint e o registro na configuração;
- treina a rede num problema sintético de duas classes (listras verticais × horizontais com ruído e mesmo brilho médio). O teste exige pelo menos 90% de acerto, recarrega o checkpoint salvo para conferir o mesmo resultado e verifica a linha gravada no registro.

Depois do treino final, os dois checkpoints foram recarregados e reproduziram exatamente a acurácia de validação registrada.

### 3.x Código — CNN

O núcleo da arquitetura em `src/modelo.py`:

```python
entrada = keras.Input((tamanho, tamanho, canais))
x = entrada
for f in filtros:                       # (64, 128, 256)
    for _ in range(2):
        x = layers.Conv2D(f, 3, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(dropout)(x)
x = layers.GlobalAveragePooling2D()(x)  # mesmo vetor de 256 para 28x28 e 56x56
saida = layers.Dense(n_classes, activation='softmax')(x)
```

O *data augmentation* de cada lote de treino, também em `src/modelo.py`:

```python
k = max(1, round(deslocamento * h))     # 7% do lado: 2 px em 28x28, 4 px em 56x56
x = np.where(rng.random(n)[:, None, None, None] < 0.5, x[:, :, ::-1], x)   # espelho
dy, dx = rng.integers(-k, k + 1, (2, n))                                   # deslocamento
```

### 4.x Resultados do treinamento

| Condição | Entrada | Parâmetros | Épocas rodadas | Melhor época | Acurácia de treino* | Acurácia de validação | Tempo total | Tempo por época |
|---|---|---|---|---|---|---|---|---|
| Sem upscaling | 28 × 28 | 1.149.514 | 50 | 47 | 97,05% | **95,25%** | 797 s | 15,9 s |
| Com upscaling (bicúbica) | 56 × 56 | 1.149.514 | 50 | 42 | 97,15% | **95,30%** | 2.559 s | 51,2 s |

\* Média do modo de treino, com *dropout* e *augmentation* ativos, na melhor época. Hiperparâmetros: taxa 0,003 e *dropout* 0,3 nas duas condições.

As curvas de aprendizagem estão em `resultados/figuras/curvas_treino.png`, e as duas condições se comportam de forma muito parecida. A acurácia de validação passa de 90% na 4ª época nas duas resoluções, e a taxa de aprendizado foi reduzida 6 vezes em cada uma.

Os dois treinos foram até o limite de 50 épocas, mas nas últimas 10 épocas a validação variou menos de 0,3 ponto: de 94,97% a 95,25% em 28 × 28 e de 95,02% a 95,30% em 56 × 56. Um limite maior não deve mudar as conclusões.

O sobreajuste diminuiu em relação à versão anterior. Na melhor época, a acurácia de treino fica cerca de 1,8 ponto acima da de validação, contra cerca de 3 pontos antes, mesmo com uma rede quatro vezes maior. Parte dessa diferença vem de a acurácia de treino ser medida com *dropout* e *augmentation* ativos. A perda de validação termina em 0,157 em 28 × 28 e 0,148 em 56 × 56.

Na validação, as duas condições ficaram **empatadas**: 95,25% sem upscaling e 95,30% com upscaling bicúbico. São 0,05 ponto percentual, ou 3 imagens em 6.000. O erro padrão de uma acurácia de 95% em 6.000 amostras é de cerca de 0,28 ponto.

Esse resultado é esperado. A interpolação bicúbica estima os novos pixels a partir dos vizinhos e não acrescenta informação à imagem. Com a mesma arquitetura, cada filtro passa a cobrir uma parte menor da imagem.

O custo, por outro lado, é claro. Cada época em 56 × 56 levou 3,2 vezes mais tempo, já que cada imagem tem 4 vezes mais pixels, e o treino completo levou 43 minutos, contra 13 minutos em 28 × 28. A acurácia no conjunto de teste e a análise por classe estão na seção de avaliação.

**Variação entre seeds.** Para separar o efeito da resolução da variação do próprio treino, o treino final foi repetido com as seeds 43 e 44 (`python -m src.treinar_seeds`), sem mudar mais nada. A seed muda os pesos iniciais, a ordem dos lotes, o *augmentation* e o *dropout*. Os modelos entregues continuam sendo os da seed 42. A diferença é sempre 56 × 56 menos 28 × 28, pareada por seed, com intervalo de 95% pela distribuição t com 2 graus de liberdade; o McNemar usa o teste, com correção de Bonferroni (0,05 / 3 ≈ 0,017).

| Seed | Validação 28 | Validação 56 | Teste 28 | Teste 56 | McNemar b / c | p |
|---|---|---|---|---|---|---|
| 42 | 95,25% | 95,30% | 94,83% | 94,78% | 151 / 146 | 0,82 |
| 43 | 95,20% | 94,90% | 94,45% | 94,06% | 198 / 159 | 0,044 |
| 44 | 95,25% | 95,10% | 94,49% | 94,57% | 144 / 152 | 0,68 |
| **Média (desvio)** | 95,23% (0,03) | 95,10% (0,20) | 94,59% (0,21) | 94,47% (0,37) | | |

A diferença média foi de −0,13 ponto na validação (IC 95% de −0,57 a +0,30) e −0,12 ponto no teste (IC 95% de −0,72 a +0,48). Os dois intervalos contêm o zero, e nenhum McNemar passa na correção de Bonferroni. O único p-valor abaixo de 0,05 (seed 43, em que o treino em 56 × 56 parou na 32ª época) favorece a resolução original. A variação entre seeds, de 0,2 a 0,4 ponto no teste, é do tamanho da diferença entre as condições. Em média, o treino levou 699 s em 28 × 28 e 2.056 s em 56 × 56, 2,9 vezes mais. Os resultados estão em `resultados/seeds/`.

**Melhorias a partir da primeira versão.** A rede anterior (32, 64 e 128 filtros, sem *augmentation*) tinha chegado a 94,80% de validação em 28 × 28 e 94,77% em 56 × 56. As curvas mostravam sobreajuste: a acurácia de treino passava de 97,5% enquanto a de validação parava perto de 94,7% desde a 15ª época. Para atacar isso, três variantes foram comparadas em 28 × 28 com as mesmas regras (taxa 0,003, *dropout* 0,2, até 40 épocas, paciência 8). A escolha usou só a validação (`python -m src.piloto_melhorias`, históricos em `resultados/pilotos/melhorias/`):

| Variante | Parâmetros | Acurácia de treino | Acurácia de validação | Tempo por época |
|---|---|---|---|---|
| Rede anterior | 289.066 | 98,08% | 94,47% | 10,4 s |
| Rede anterior com *augmentation* | 289.066 | 95,49% | 94,73% | 12,0 s |
| **Rede com o dobro de filtros e *augmentation*** | 1.149.514 | 97,21% | **95,37%** | 16,0 s |

O *augmentation* sozinho reduziu a distância entre treino e validação de 3,6 para 0,8 ponto, mas subiu a validação só 0,26 ponto: a rede menor passou a não ter capacidade para aprender as variações. Com o dobro de filtros, a validação subiu 0,9 ponto. Na versão final, depois da nova busca, a validação subiu 0,45 ponto em 28 × 28 e 0,53 ponto em 56 × 56 em relação à versão anterior.

**Limitações.**
- Foram só três seeds por condição, o que deixa o intervalo da diferença em cerca de ±0,5 ponto.
- A busca usou no máximo 15 épocas, enquanto o treino final usou até 50. No treino final, a validação estava em 92,78% (28 × 28) na 15ª época e ainda subiu mais de 2 pontos depois, então a busca compara as combinações antes de elas convergirem. O piloto, com 40 épocas, chegou a 95,37% com *dropout* 0,2, e a busca escolheu 0,3; essas diferenças ficam dentro do ruído de uma seed.
- A busca foi feita só em 28 × 28.
- O upscaling avaliado foi apenas o bicúbico. Uma técnica de super-resolução aprendida, como os modelos do módulo `dnn_superres` da OpenCV citados no enunciado, poderia levar a um resultado diferente.
