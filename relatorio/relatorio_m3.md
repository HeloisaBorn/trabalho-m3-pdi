<!-- Relatório consolidado do trabalho M3. Fonte única do .docx e do PDF:
     python relatorio/gerar_relatorio.py   (gera relatorio/relatorio_m3.docx e .pdf com o Word)
     Convenções do gerador: "![Título|largura em cm](caminho)" vira figura numerada com fonte;
     um parágrafo "Tabela: título" antes de uma tabela vira legenda numerada.
     Os números vêm de resultados/ (configs e históricos do treino, resultados/avaliacao/metricas.json).
     Seções de origem: secao_dados_preprocessamento.md (Born), secao_cnn_treinamento.md (Gustavo),
     secao_avaliacao_inferencia.md (João Paulo). -->

# 1 ENUNCIADO DO PROJETO

O Projeto Final M3 da disciplina de Processamento de Imagens tem como tema a classificação de imagens com aprendizado de máquina. O sistema deve ser desenvolvido em Python e entregue funcionando, e deve:

1. aplicar e justificar pelo menos um filtro ou pré-processamento nas imagens de entrada, com a OpenCV ou biblioteca equivalente;
2. usar uma rede neural convolucional (CNN) para classificar uma das três bases indicadas: CIFAR-10, Fashion-MNIST ou Malaria;
3. escolher uma técnica de *upscaling* para aumentar o tamanho das imagens e comparar o resultado do modelo com e sem *upscaling*;
4. usar 80% da base para treino e 20% para teste caso a base não venha dividida;
5. testar o modelo treinado e mostrar a acurácia no conjunto de teste.

O enunciado também exige exibir a imagem usada na inferência junto com a acurácia, e pede que o algoritmo reconheça pelo menos 80% do conjunto de teste para a pontuação completa. Na apresentação, a inferência pode ser testada com qualquer imagem. Como pontuação extra, propõe-se classificar ao vivo um objeto mostrado à câmera do computador, com inferência em CPU.

# 2 CONTEXTO DA APLICAÇÃO

Muita imagem chega ao computador com pouca resolução, como o quadro de uma câmera de segurança ou o recorte de um objeto distante. O *upscaling* aumenta o número de pixels e costuma ser a primeira ideia para dar mais detalhe a um modelo.

Falta saber se esses pixels a mais ajudam uma CNN ou só deixam o processamento mais caro. Para testar isso, o grupo treinou a mesma CNN em duas condições que diferem só na resolução de entrada: as imagens originais, de 28 × 28 pixels, e as mesmas imagens ampliadas para 56 × 56 por interpolação bicúbica.

A base escolhida foi o Fashion-MNIST (XIAO; RASUL; VOLLGRAF, 2017). São 70.000 imagens em tons de cinza de peças de vestuário da loja Zalando, com 28 × 28 pixels e dez classes equilibradas: camiseta, calça, pulôver, vestido, casaco, sandália, camisa, tênis, bolsa e bota. Com 28 × 28 pixels, ampliar a imagem faz sentido e o treino em 56 × 56 ainda cabe numa GPU comum. As classes também são objetos do dia a dia, fáceis de fotografar ou mostrar à câmera na apresentação, e a base é conhecida o bastante para comparar a acurácia com a da literatura.

# 3 DESENVOLVIMENTO

O trabalho foi dividido em três frentes, uma por integrante, e cada frente consome os artefatos da anterior: dados → CNN → avaliação e inferência.

Tabela: Divisão do trabalho

| Integrante | Frente | Principais arquivos |
|---|---|---|
| Heloisa Cavalcante Born | Dados, pré-processamento e *upscaling* | `src/dados.py`, `src/preprocessamento.py` |
| Gustavo Corrêa de Mello | Arquitetura da CNN e treinamento | `src/modelo.py`, `notebooks/treino_cnn.ipynb` |
| João Paulo Jorge Aimi | Avaliação no teste e inferência | `src/avaliacao.py`, `src/inferencia.py`, `notebooks/avaliacao_inferencia.ipynb` |

## 3.1 Base de imagens e divisão dos dados

A divisão oficial do Fashion-MNIST, com 60.000 imagens de treino e 10.000 de teste, foi preservada, como pede o enunciado para bases já divididas. Do treino oficial, uma permutação com seed 42 separou 6.000 imagens (10%) para validação e manteve 54.000 para treino. Os mesmos exemplos, na mesma ordem, são usados nas duas condições.

A validação serve para escolher hiperparâmetros e a melhor época de treino. O conjunto de teste fica reservado para a avaliação final e não participa de nenhuma escolha.

## 3.2 Pré-processamento e upscaling

As intensidades de 8 bits são convertidas para `float32` e divididas por 255. Essa normalização coloca as entradas originais em [0, 1] e aplica a mesma escala a todas as divisões. Ela não usa nenhuma estatística do teste e deixa as entradas numa faixa confortável para o otimizador, sem mudar a relação entre os níveis de cinza.

A condição de referência mantém 28 × 28 pixels. Na condição com *upscaling*, a interpolação bicúbica da OpenCV (`cv2.INTER_CUBIC`) dobra as duas dimensões depois da normalização, e as imagens passam a ter 56 × 56. A bicúbica foi escolhida porque estima cada pixel novo a partir de uma vizinhança 4 × 4 e produz bordas mais suaves que a interpolação bilinear ou por vizinho mais próximo.

O fator ficou em 2, como o enunciado recomenda: só isso já quadruplica o número de pixels e o custo do treino. A bicúbica pode extrapolar [0, 1] perto de transições de intensidade. Esses valores são preservados na entrada da rede, e o recorte para [0, 1] é usado apenas para exibir as figuras. A Figura 1 compara as duas versões de uma imagem de cada classe.

![Imagens de treino, uma por classe: originais com pixels replicados (acima) e ampliadas pela interpolação bicúbica para 56 × 56 (abaixo)|16](../resultados/exemplos_upscaling.png)

Na inferência com fotos, descrita na seção 3.6, são aplicados outros filtros da OpenCV: suavização gaussiana, limiar de Otsu, abertura e fechamento morfológicos, inversão de intensidades e redução com `INTER_AREA`. A Tabela 2 resume os pré-processamentos e a justificativa de cada um.

Tabela: Pré-processamentos aplicados e justificativa

| Etapa | Onde | Justificativa |
|---|---|---|
| Normalização por 255 | treino, teste e inferência | escala comum e estável para o otimizador, sem usar estatísticas do teste |
| Interpolação bicúbica 28 → 56 | condição com *upscaling* | técnica de *upscaling* avaliada no trabalho |
| Inversão de intensidades | inferência | a base tem peça clara sobre fundo preto; fotos costumam ter fundo claro |
| Suavização gaussiana 5 × 5 | inferência | reduz o ruído do sensor antes da limiarização |
| Limiar de Otsu | inferência | separa peça e fundo sem limiar fixo |
| Abertura e fechamento | inferência | removem ruído isolado e preenchem furos da máscara |
| Redução com `INTER_AREA` | inferência | calcula a média dos pixels de origem e evita *aliasing* na redução para 28 × 28 |

## 3.3 Arquitetura da CNN

O enunciado pede que se compare o modelo com e sem *upscaling*. Para que a diferença de acurácia venha só da resolução da entrada, as duas condições usam a mesma arquitetura, com o mesmo número de parâmetros, e o mesmo protocolo de treino, hiperparâmetros incluídos.

A rede termina em *Global Average Pooling* (GAP), que calcula a média de cada mapa de ativação final, qualquer que seja o tamanho do mapa. Assim, a camada densa recebe sempre um vetor de 256 posições, e a rede tem 1.149.514 parâmetros tanto em 28 × 28 quanto em 56 × 56. Com uma camada `Flatten`, a camada densa ganharia mais pesos à medida que a imagem cresce, e a comparação misturaria resolução com capacidade do modelo.

A entrada é uma imagem em tons de cinza de H × W × 1. Em seguida vêm três blocos, com 64, 128 e 256 filtros. Cada bloco aplica duas vezes a sequência convolução 3 × 3 (*padding* `same`, sem viés), *Batch Normalization* e ReLU. Depois vêm *max pooling* 2 × 2 e *dropout*. Após o GAP, uma camada densa com *softmax* produz as probabilidades das 10 classes.

Duas convoluções 3 × 3 em sequência cobrem uma região 5 × 5 com 18 pesos por canal, contra 25 de um núcleo 5 × 5, e ainda ganham uma não linearidade no meio. O viés das convoluções é omitido porque o *Batch Normalization* seguinte já aprende um deslocamento. Os mapas finais têm 3 × 3 na entrada de 28 × 28 e 7 × 7 na de 56 × 56. Como os núcleos têm o mesmo tamanho nas duas resoluções, na imagem ampliada cada filtro cobre uma parte menor da peça.

A primeira versão da rede tinha metade dos filtros (32, 64 e 128), 289.066 parâmetros e treinava sem *data augmentation*. Ela chegou a 94,80% de validação em 28 × 28, mas com sobreajuste: a acurácia de treino passava de 97,5%. Um piloto em 28 × 28, decidido só pela validação (`src/piloto_melhorias.py`), comparou três variantes com as mesmas regras:

Tabela: Piloto de melhorias em 28 × 28 (até 40 épocas)

| Variante | Parâmetros | Acurácia de treino | Acurácia de validação |
|---|---|---|---|
| Rede anterior | 289.066 | 98,08% | 94,47% |
| Rede anterior com *augmentation* | 289.066 | 95,49% | 94,73% |
| **Dobro de filtros e *augmentation*** | 1.149.514 | 97,21% | **95,37%** |

O *augmentation* sozinho reduziu a distância entre treino e validação de 3,6 para 0,8 ponto, mas a rede menor não tinha capacidade para aproveitá-lo. Com o dobro de filtros, a validação subiu 0,9 ponto, e essa foi a configuração adotada.

O *Batch Normalization* usa momentum 0,9 em vez do padrão 0,99. Num piloto com 10.800 imagens de treino, 1.200 de validação e 6 épocas, o padrão levou a acurácia de treino a 87,4%, enquanto a de validação ficou entre 10% e 16% nas três primeiras épocas. A validação usa médias móveis acumuladas durante o treino, e com momentum 0,99 essas médias levam centenas de passos para acompanhar os pesos. Com 0,9, a validação acompanhou o treino desde a primeira época: 76,8% contra 10,8%, no mesmo subconjunto.

## 3.4 Treinamento e busca de hiperparâmetros

A perda é a entropia cruzada categórica, minimizada pelo Adam, com lotes de 128 imagens e no máximo 50 épocas. Três *callbacks* monitoram a validação:
- `ModelCheckpoint` salva os pesos da época com maior acurácia de validação;
- `EarlyStopping` (paciência 8) interrompe o treino quando essa acurácia para de melhorar;
- `ReduceLROnPlateau` divide a taxa de aprendizado por 2 após 4 épocas sem queda da perda de validação.

Durante o treino, cada lote passa por *data augmentation*, sorteado imagem a imagem: espelho horizontal com probabilidade 1/2 e deslocamento inteiro de até 7% do lado em cada eixo (até 2 pixels em 28 × 28 e 4 pixels em 56 × 56), com a borda preenchida pela cor do fundo. Como o deslocamento é proporcional ao tamanho, as duas condições recebem a mesma transformação. A validação e o teste não passam por *augmentation*. As transformações são feitas em NumPy, fora do modelo: assim os arquivos `.keras` continuam sendo uma CNN comum, e a avaliação e a inferência não mudam.

`keras.utils.set_random_seed(42)` fixa as seeds do Python, do NumPy e do *backend*. Cada execução grava o checkpoint (`.keras`), o histórico por época e um JSON com seed, resolução, hiperparâmetros, melhor época, tempo e dispositivo.

Uma única seed não separa o efeito da resolução da variação natural do treino, porque a seed muda os pesos iniciais, a ordem dos lotes, o *augmentation* e o *dropout*. Por isso, o treino final foi repetido com as seeds 43 e 44 (`src/treinar_seeds.py`), sem mudar dados, rede, hiperparâmetros ou divisão. Cada seed treina as duas condições e forma um par. Os modelos da seed 42 são os entregues; os das outras seeds servem só para medir a variação. A comparação usa:
- média e desvio padrão amostral de cada condição nas 3 seeds;
- a diferença pareada (56 × 56 menos 28 × 28) dentro de cada seed, com intervalo de 95% pela distribuição t de Student com 2 graus de liberdade (t = 4,303);
- o teste exato de McNemar no conjunto de teste, seed a seed (seção 3.5). Como são 3 testes, aplica-se a correção de Bonferroni: cada p-valor é comparado com 0,05 / 3 ≈ 0,017.

A taxa de aprendizado inicial e o *dropout* foram escolhidos por busca em grade 3 × 3: taxa em {0,003; 0,001; 0,0003} e *dropout* em {0,2; 0,3; 0,4}. Cada combinação foi treinada em 28 × 28 por até 15 épocas, já com a rede final e o *augmentation*, e o critério foi a maior acurácia de validação. A busca foi feita só em 28 × 28 porque custa menos de um terço do tempo. A configuração escolhida foi aplicada às duas resoluções, para que nenhuma delas tivesse a vantagem de uma busca própria.

A combinação vencedora foi taxa 0,003 com *dropout* 0,3, com 94,17% de validação (Figura 2). Com 0,0003, as acurácias ficaram entre 92,47% e 93,78%; com 0,001, entre 93,35% e 94,13%; e com 0,003, entre 93,47% e 94,17%. As diferenças entre as melhores combinações são de poucos décimos, comparáveis ao ruído de uma única seed.

![Acurácia de validação na busca de hiperparâmetros (28 × 28, até 15 épocas)|9](../resultados/figuras/busca_hiperparametros.png)

O treino foi feito numa GPU NVIDIA GeForce RTX 4060 (8 GB), com Keras 3.15.1 sobre PyTorch 2.15.0 e Python 3.14.5. O formato `.keras` não depende do *backend*, e os modelos foram carregados em CPU na avaliação e na inferência. No total, contando pilotos, buscas e versões finais, a rede foi treinada 37 vezes, somando 772 épocas e cerca de 4 h 17 min de treino.

## 3.5 Avaliação no conjunto de teste

Os dois checkpoints são avaliados no teste oficial, com 10.000 imagens e 1.000 por classe. As imagens passam pela mesma função `preparar_imagens` usada no treino. Assim, os dois modelos veem exatamente as mesmas imagens, na mesma ordem, e as diferenças de acerto vêm só da condição de *upscaling*. Para cada modelo são calculados:
- a acurácia de teste, com intervalo de 95% pela aproximação normal: p ± 1,96 · √(p(1 − p)/n);
- a matriz de confusão 10 × 10 (linhas = classe real, colunas = classe prevista);
- precisão, revocação e F1 por classe, e o F1 macro (média simples entre as classes);
- o tempo de inferência em CPU, para o teste inteiro e para uma imagem por vez.

Como os dois modelos são avaliados nas mesmas imagens, as duas acurácias não são independentes. Por isso, comparar os intervalos de 95% não é o teste adequado. Usamos o teste exato de McNemar, que considera apenas as imagens em que os modelos discordam: b imagens em que só o modelo 28 × 28 acerta e c em que só o 56 × 56 acerta.

Se os dois modelos tivessem o mesmo desempenho, cada discordância cairia para um lado com probabilidade 1/2, então b segue uma distribuição binomial com n = b + c tentativas e p = 1/2. O p-valor bilateral é o dobro da probabilidade de um resultado tão desequilibrado quanto o observado, limitado a 1.

## 3.6 Inferência com uma imagem qualquer

Uma foto comum é muito diferente das imagens da base. Ela é colorida, tem fundo claro, a peça aparece pequena e fora do centro e a resolução é alta. Por isso, `src/inferencia.py` reproduz os passos usados pelos autores na construção do Fashion-MNIST, que recortaram a peça, reduziram o lado maior para 28 pixels, centralizaram a imagem e inverteram as intensidades (XIAO; RASUL; VOLLGRAF, 2017). A função `adaptar_imagem` aplica, em ordem:

1. Converte a imagem para cinza de 8 bits, seja ela BGR, BGRA (a transparência vira fundo branco), 16 bits ou ponto flutuante. Fotos maiores que 512 pixels são reduzidas já nesse passo.
2. Inverte as intensidades (255 − I) quando o fundo é claro, isto é, quando a mediana de uma moldura de 5% da borda passa de 127.
3. Segmenta a peça com suavização gaussiana, limiar de Otsu, abertura e fechamento morfológicos. Componentes conexos com menos de 2% da área do maior são descartados.
4. Subtrai o nível do fundo, zera a região fora da máscara com borda suave e estica o contraste até a peça ocupar a faixa de 0 a 255.
5. Centraliza a caixa delimitadora da máscara num quadrado preto e reduz o quadrado para 28 × 28 com `INTER_AREA`.

Imagens que já têm 28 × 28 e fundo escuro, como as do próprio teste, passam sem alteração. O resultado entra em `preparar_imagens`, exatamente como no treino, e cada modelo devolve as probabilidades das 10 classes.

A figura de saída mostra, como exige o enunciado:
- a imagem de entrada e a segmentação da peça;
- a entrada de cada modelo;
- a classe prevista e a confiança da predição, que é a probabilidade da classe escolhida;
- a acurácia de cada modelo no teste.

A confiança vale só para aquela imagem. A acurácia resume o desempenho do modelo nas 10.000 imagens de teste.

Fotos reais não têm rótulo, então a adaptação foi conferida com 1.000 fotos simuladas. Cada uma parte de uma imagem do teste: a peça é invertida, ampliada para 220 a 400 pixels e posicionada em lugar aleatório de um quadro 640 × 480 com fundo claro, gradiente de iluminação e ruído. Em seguida, a foto é adaptada de volta e classificada (Figura 3).

![Fotos simuladas (acima), imagens recuperadas pela adaptação (meio) e originais da base (abaixo)|15](../resultados/figuras/fotos_simuladas.png)

Para a pontuação extra, a opção `--camera N` lê a webcam pela OpenCV e classifica cada quadro ao vivo, usando só o quadrado central marcado na tela. Os comandos de uso são:

```
python -m src.avaliacao --cpu              # métricas, matrizes de confusão e figuras
python -m src.inferencia foto.jpg --cpu    # qualquer foto, nos dois modelos
python -m src.inferencia --teste 42 --cpu  # imagem 42 do teste oficial
python -m src.inferencia --camera 0 --cpu  # webcam ao vivo (extra)
```

## 3.7 Verificação

O código tem 17 testes automatizados (`python -m unittest discover -s tests`), e todos passam:
- confirmam que as duas resoluções têm o mesmo número de parâmetros e que a saída da rede é uma distribuição de probabilidade;
- confirmam que entradas incompatíveis são rejeitadas no treino;
- treinam a rede num problema sintético e recarregam o checkpoint salvo;
- conferem o *data augmentation*: o objeto nunca some, o deslocamento respeita o limite de cada resolução e há espelhos e deslocamentos variados;
- conferem as métricas e o p-valor de McNemar em exemplos calculados à mão;
- conferem o resumo das seeds: média, desvio, intervalo de 95% e o pareamento das duas condições por seed;
- verificam a adaptação de imagens: fundo claro e escuro, transparência, 16 bits e caminhos com acentos.

A avaliação e a inferência rodaram só em CPU (AMD Ryzen 7 5700), com Keras 3.16.0 sobre PyTorch 2.15.0 e OpenCV 5.1.0.

# 4 CÓDIGOS IMPORTANTES

**Pré-processamento compartilhado** (`src/preprocessamento.py`), usado no treino, na avaliação e na inferência:

```python
def preparar_imagens(imagens, tamanho=28):
    """Converte um lote uint8 (N, 28, 28) para float32 (N, tamanho, tamanho, 1)."""
    normalizadas = imagens.astype(np.float32) / np.float32(255)
    if tamanho == 28:
        return normalizadas[..., None]
    ampliadas = np.empty((len(imagens), tamanho, tamanho, 1), dtype=np.float32)
    for destino, imagem in zip(ampliadas, normalizadas):
        destino[..., 0] = cv2.resize(imagem, (tamanho, tamanho), interpolation=cv2.INTER_CUBIC)
    return ampliadas
```

**Arquitetura da CNN** (`src/modelo.py`):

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

**Protocolo de treino** (`src/modelo.py`): os pesos são escolhidos pela validação, nunca pelo teste.

```python
callbacks = [
    keras.callbacks.ModelCheckpoint(pasta / f'{nome}.keras', monitor='val_accuracy', save_best_only=True),
    keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=paciencia, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=max(1, paciencia // 2)),
    keras.callbacks.CSVLogger(pasta / f'{nome}_historico.csv'),
]
hist = modelo.fit(_LotesAumentados(x_treino, y_treino, lote, seed),   # augmentation só no treino
                  validation_data=(x_val, y_val), epochs=epocas, callbacks=callbacks)
```

**Data augmentation de cada lote de treino** (`src/modelo.py`, função `aumentar`):

```python
k = max(1, round(deslocamento * h))     # 7% do lado: 2 px em 28x28, 4 px em 56x56
x = np.where(rng.random(n)[:, None, None, None] < 0.5, x[:, :, ::-1], x)   # espelho
dy, dx = rng.integers(-k, k + 1, (2, n))                                   # deslocamento
```

**Teste exato de McNemar** (`src/avaliacao.py`):

```python
def mcnemar(acerta_a, acerta_b):
    so_a = int(np.sum(acerta_a & ~acerta_b))   # só o primeiro modelo acerta
    so_b = int(np.sum(~acerta_a & acerta_b))   # só o segundo acerta
    n = so_a + so_b
    if n == 0:
        return {"so_a": 0, "so_b": 0, "p_valor": 1.0}
    cauda = sum(math.comb(n, k) for k in range(min(so_a, so_b) + 1))
    return {"so_a": so_a, "so_b": so_b, "p_valor": min(1.0, 2 * cauda / 2**n)}
```

**Adaptação de uma foto ao formato da base** (`src/inferencia.py`, trecho):

```python
cinza = para_cinza(imagem)
if nivel_borda(cinza) > 127:            # fundo claro: a base tem peça clara em fundo preto
    cinza = 255 - cinza
suave = cv2.GaussianBlur(cinza, (5, 5), 0)
_, mascara = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, pequeno)    # remove ruído isolado
mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, grande)    # preenche furos
x, y, w, h = cv2.boundingRect(mascara)
# ... subtrai o fundo, zera fora da máscara, estica o contraste e centraliza num quadrado
entrada = cv2.resize(quadrado, (28, 28), interpolation=cv2.INTER_AREA)
probs = modelo(preparar_imagens(entrada[None], tamanho), training=False)
```

# 5 RESULTADOS

## 5.1 Treinamento

Tabela: Resultados do treinamento nas duas condições

| Condição | Entrada | Parâmetros | Épocas | Melhor época | Acurácia de validação | Tempo total | Tempo por época |
|---|---|---|---|---|---|---|---|
| Sem *upscaling* | 28 × 28 | 1.149.514 | 50 | 47 | **95,25%** | 797 s | 15,9 s |
| Com *upscaling* (bicúbica) | 56 × 56 | 1.149.514 | 50 | 42 | **95,30%** | 2.559 s | 51,2 s |

As curvas de aprendizagem (Figura 4) mostram as duas condições com comportamento muito parecido. A acurácia de validação passa de 90% na 4ª época nas duas resoluções. Os dois treinos foram até o limite de 50 épocas, mas nas últimas 10 a validação variou menos de 0,3 ponto. Na melhor época, a acurácia de treino fica cerca de 1,8 ponto acima da de validação, contra cerca de 3 pontos na primeira versão, sem *augmentation*. Como os pesos salvos são os da melhor época de validação, o sobreajuste das épocas seguintes não chega ao modelo entregue.

![Curvas de perda e acurácia de treino (tracejado) e validação (contínuo) nas duas resoluções|16](../resultados/figuras/curvas_treino.png)

Cada época em 56 × 56 levou 3,2 vezes mais tempo, porque cada imagem tem 4 vezes mais pixels: o treino completo levou 43 minutos, contra 13 minutos em 28 × 28. Em relação à primeira versão da rede, a validação subiu 0,45 ponto em 28 × 28 e 0,53 ponto em 56 × 56.

**Variação entre seeds.** A Tabela 5 mostra o treino final repetido com as seeds 43 e 44. A acurácia de teste desta tabela vem das predições feitas na GPU logo após cada treino; para o modelo 28 × 28 da seed 42, ela difere em uma imagem da avaliação em CPU da seção 5.2, por arredondamento de ponto flutuante.

Tabela: Treino final com três seeds (Δ = 56 × 56 menos 28 × 28, em pontos percentuais; b e c = imagens de teste que só o modelo 28 × 28 ou só o 56 × 56 acerta)

| Seed | Validação 28 | Validação 56 | Δ validação | Teste 28 | Teste 56 | Δ teste | McNemar b / c | p |
|---|---|---|---|---|---|---|---|---|
| 42 | 95,25% | 95,30% | +0,05 | 94,83% | 94,78% | −0,05 | 151 / 146 | 0,82 |
| 43 | 95,20% | 94,90% | −0,30 | 94,45% | 94,06% | −0,39 | 198 / 159 | 0,044 |
| 44 | 95,25% | 95,10% | −0,15 | 94,49% | 94,57% | +0,08 | 144 / 152 | 0,68 |
| Média | 95,23% | 95,10% | −0,13 | 94,59% | 94,47% | −0,12 | | |
| Desvio padrão | 0,03 | 0,20 | 0,18 | 0,21 | 0,37 | 0,24 | | |
| IC 95% de Δ | | | −0,57 a +0,30 | | | −0,72 a +0,48 | | |

Os dois intervalos de 95% da diferença contêm o zero. No McNemar, só a seed 43 fica abaixo de 0,05 (p = 0,044), e a favor do modelo sem *upscaling*. Com a correção de Bonferroni para três testes, nenhum p-valor passa de 0,017. Nessa seed, o treino em 56 × 56 parou cedo pelo *early stopping* (32 épocas, melhor na 24ª) e terminou 0,39 ponto abaixo no teste.

Trocar a seed mexe tanto quanto trocar a resolução: o desvio padrão entre seeds, de 0,2 a 0,4 ponto no teste, é do tamanho da diferença média entre as condições. O custo também se confirmou: em média, o treino levou 699 s em 28 × 28 e 2.056 s em 56 × 56, 2,9 vezes mais.

## 5.2 Acurácia no conjunto de teste

Tabela: Acurácia no conjunto de teste oficial (10.000 imagens)

| Condição | Acertos | Acurácia de teste | IC 95% | F1 macro |
|---|---|---|---|---|
| Sem *upscaling* (28 × 28) | 9.482 | **94,82%** | 94,39% a 95,25% | 0,9480 |
| Com *upscaling* (56 × 56) | 9.478 | **94,78%** | 94,34% a 95,22% | 0,9477 |

As duas versões passam com folga dos 80% exigidos pelo enunciado. O teste ficou de 0,4 a 0,5 ponto abaixo da validação, o que era de esperar: a validação escolheu a época e os hiperparâmetros, então é um pouco otimista. Em relação à primeira versão da rede, que tinha 93,88% e 94,10% no teste, a acurácia subiu 0,94 ponto em 28 × 28 e 0,68 ponto em 56 × 56.

O modelo sem *upscaling* acertou 4 imagens a mais, uma diferença de −0,04 ponto percentual para o *upscaling*. A Tabela 7 detalha a concordância entre os modelos.

Tabela: Concordância entre os dois modelos no teste

| Situação | Imagens |
|---|---|
| Os dois acertam | 9.332 |
| Só o modelo 28 × 28 acerta | 150 |
| Só o modelo 56 × 56 acerta | 146 |
| Os dois erram | 372 |

Nas 296 imagens em que os modelos discordam, o teste exato de McNemar dá p = 0,86. Uma diferença desse tamanho aparece com frequência por acaso quando os modelos são equivalentes. Os dois dão a mesma resposta em 96,7% das imagens.

O custo do *upscaling* também aparece na inferência. Em CPU, classificar o teste inteiro levou cerca de 38 s com o modelo 56 × 56 e 10 s com o 28 × 28. Uma imagem isolada levou cerca de 15 ms no modelo 56 × 56 e 8 ms no 28 × 28. Com a rede mais larga, o número de pixels passou a pesar também na predição de uma imagem só.

## 5.3 Erros por classe

As matrizes de confusão (Figura 5) são muito parecidas nas duas condições. Os erros se concentram nas quatro peças de parte de cima: camiseta, pulôver, casaco e camisa respondem por 76% dos erros em 28 × 28 (392 de 518) e 77% em 56 × 56 (402 de 522).

![Matrizes de confusão no teste: sem upscaling (esquerda) e com upscaling (direita)|16](../resultados/figuras/matrizes_confusao.png)

Tabela: Revocação (acurácia da classe) e F1 por classe no teste

| Classe | Revocação 28 × 28 | Revocação 56 × 56 | F1 28 × 28 | F1 56 × 56 |
|---|---|---|---|---|
| Camiseta | 91,0% | 90,6% | 0,908 | 0,901 |
| Calça | 99,3% | 99,4% | 0,995 | 0,994 |
| Pulôver | 92,0% | 91,5% | 0,929 | 0,922 |
| Vestido | 95,2% | 94,8% | 0,948 | 0,953 |
| Casaco | 94,9% | 94,6% | 0,926 | 0,931 |
| Sandália | 99,0% | 98,8% | 0,990 | 0,990 |
| Camisa | **82,9%** | **83,1%** | 0,848 | 0,843 |
| Tênis | 98,1% | 98,8% | 0,971 | 0,975 |
| Bolsa | 99,5% | 99,7% | 0,993 | 0,995 |
| Bota | 96,3% | 96,5% | 0,972 | 0,976 |

Camisa é a classe mais difícil nos dois modelos. As confusões mais frequentes são:
- camisa → camiseta: 72 imagens em 28 × 28 e 80 em 56 × 56;
- camiseta → camisa: 61 e 67;
- camisa → casaco: 47 e 38.

Em 28 × 28, essas peças têm a mesma silhueta e se distinguem por gola, botões, mangas e textura, detalhes que ocupam poucos pixels. Calças, sandálias, bolsas e tênis passam de 98% porque têm formatos únicos. Os calçados se confundem principalmente entre si: bota → tênis (32 e 29 imagens) e tênis → bota (16 e 9).

As maiores variações por classe entre as condições foram tênis (+0,7 ponto com *upscaling*) e pulôver (−0,5 ponto). Com 1.000 imagens por classe, o erro padrão de cada revocação é de cerca de 0,5 a 1 ponto, então nenhuma variação vai além do ruído, e elas se compensam no total.

A Figura 6 mostra os erros de maior confiança. Vários são ambíguos até para uma pessoa, como uma regata rotulada como camiseta e prevista como vestido pelos dois modelos, uma calça de peça única prevista como vestido e uma sandália fechada prevista como tênis.

![Erros com maior confiança no teste, para cada modelo|15](../resultados/figuras/exemplos_erros.png)

## 5.4 Inferência e demonstração

A Figura 7 mostra a saída da inferência para uma calça em foto simulada, com fundo claro e peça fora do centro. A figura traz a imagem de entrada, a segmentação, a entrada de cada modelo, a confiança por classe e a acurácia de teste de cada modelo. Os dois modelos classificam a peça corretamente, com 100,0% de confiança.

![Saída da inferência para uma foto: classe prevista, confiança da predição e acurácia de cada modelo no teste|16](../resultados/inferencia/foto_simulada_calca.png)

Nas 1.000 fotos simuladas, a acurácia foi de 92,5% com o modelo 28 × 28 e 92,7% com o 56 × 56. Nas mesmas 1.000 imagens originais, os dois modelos acertam 95,7%. A adaptação custa uns 3 pontos, mesmo com a imagem recuperada quase igual à original a olho nu.

A perda vem principalmente de partes escuras da peça, como solas e estampas, que o limiar de Otsu pode tratar como fundo, e da reamostragem em duas etapas (ampliação e depois redução). Pré-processamento e predição de uma foto levam de 30 a 40 ms em CPU com os dois modelos, rápido o bastante para a classificação ao vivo pela webcam.

## 5.5 Testes com fotos reais e webcam

Além das fotos simuladas, a inferência foi testada com duas fotos e com a webcam, em CPU (Tabela 9). A primeira foto é uma camiseta preta fotografada com o celular sobre uma cama. A segunda é uma foto de produto de um tênis, obtida na internet, sobre fundo branco.

Na webcam foram mostrados um tênis sobre uma cadeira de tela e, para testar um objeto fora das classes, uma chave de carro sobre uma mesa. Foram salvas três capturas do tênis e duas da chave.

As capturas foram feitas com a primeira versão da rede, e os quadros originais da câmera não foram guardados. Para avaliar os modelos atuais, a região do quadrado verde foi recortada das figuras salvas e classificada de novo. Esse recorte tem resolução menor que o quadro original. Para conferir o procedimento, os modelos da primeira versão foram aplicados às regiões recortadas e repetiram a classe original em 9 das 10 predições, com confiança a até 11 pontos da original.

Tabela: Resultados com fotos reais e webcam

| Imagem | Origem | Modelo 28 × 28 | Modelo 56 × 56 | Resultado |
|---|---|---|---|---|
| Camiseta preta sobre cama | foto do celular | Camiseta (99,8%) | Camiseta (97,2%) | correto |
| Tênis sobre fundo branco | foto de produto | Tênis (100,0%) | Tênis (100,0%) | correto |
| Tênis sobre cadeira (3 capturas) | webcam | Tênis (88,5% a 98,6%) | Tênis (99,7% a 99,9%) | correto |
| Chave de carro (2 capturas) | webcam | Vestido (56,9% e 48,0%) | Bolsa (98,4% e 94,5%) | fora das classes |

As peças reais foram reconhecidas nos dois modelos, com confiança bem maior que na primeira versão da rede, que dava 68,6% e 71,2% para a camiseta. Na foto da camiseta (Figura 8), a segunda classe mais provável foi camisa, com 0,1% no modelo 28 × 28 e 2,1% no 56 × 56. A segmentação incluiu parte da textura do lençol na borda esquerda, que aparece como pixels cinza na entrada 28 × 28.

![Inferência com foto real de uma camiseta tirada com o celular|16](../resultados/inferencia/imagem_teste.png)

Na webcam, o tênis foi classificado corretamente nas três capturas, mesmo sobre o fundo com textura da cadeira (Figura 9). O modelo 56 × 56 ficou acima de 99% em todas, e o 28 × 28 entre 88,5% e 98,6%. O contraste entre o tênis e o fundo foi suficiente para o limiar de Otsu separar a peça.

![Classificação ao vivo de um tênis pela webcam; o quadrado verde marca a região classificada|10](../resultados/inferencia/webcam_tenis.png)

A chave de carro (Figura 10) expõe uma limitação da rede. A CNN só conhece as 10 classes do treino, e o *softmax* sempre reparte a probabilidade entre elas, então qualquer objeto recebe uma resposta.

Nas duas capturas, o modelo 28 × 28 respondeu vestido, com confiança perto de 50%, e o 56 × 56 respondeu bolsa, com até 98,4% de confiança. A rede mais precisa no teste não ficou mais cautelosa diante do desconhecido. Confiança alta, aqui, não quer dizer que o objeto pertença a alguma das classes.

![Objeto fora das classes de treino (chave de carro) classificado como vestido e como bolsa|10](../resultados/inferencia/webcam_chave.png)

Outro cuidado vale para a webcam: só o quadrado central do quadro é classificado. Quando a mesma foto da camiseta foi passada pelo modo câmera, o quadrado cortou parte das mangas. A primeira versão da rede respondeu vestido (70,6% e 74,5%), e a atual ainda respondeu camiseta (99,9% e 98,9%). Mesmo assim, a peça deve ficar inteira dentro do quadrado.

# 6 ANÁLISE E DISCUSSÃO

O *upscaling* bicúbico não melhorou a classificação. Com a seed 42, as duas condições empataram: 95,25% contra 95,30% na validação e 94,82% contra 94,78% no teste (McNemar p = 0,86). Repetindo o treino com mais duas seeds, a diferença média ficou em −0,13 ponto na validação e −0,12 ponto no teste, e os dois intervalos de 95% contêm o zero (Tabela 5). Nenhum teste de McNemar foi significativo após a correção de Bonferroni; o único p-valor abaixo de 0,05 (seed 43) favorece a resolução original. E o treino ficou 3,2 vezes mais lento com a seed 42, ou 2,9 vezes na média das três seeds.

A primeira versão da rede, com metade dos filtros e sem *augmentation*, levou à mesma conclusão por outro caminho. Nela, o *upscaling* ficou +0,22 ponto à frente no teste (p = 0,29), e na rede atual ficou 0,04 ponto atrás. O sinal da diferença mudou entre as duas versões, e as duas diferenças são pequenas e não significativas. Isso indica que a diferença entre as condições é ruído. Já a melhora da rede, de 0,7 a 0,9 ponto no teste, veio da capacidade e do *augmentation*, não da resolução.

O resultado não surpreende. A interpolação bicúbica estima os pixels novos a partir dos vizinhos e não acrescenta informação à imagem. Os detalhes que separam camisa, camiseta, pulôver e casaco não existem na imagem de 28 × 28, e a interpolação não tem de onde tirá-los. A CNN com *Global Average Pooling*, por sua vez, já reconhece bem a forma das peças na resolução original.

O *upscaling* tende a ser mais útil quando a técnica de fato recupera detalhes, como as redes de super-resolução, ou quando a arquitetura precisa de uma entrada maior. Um exemplo do segundo caso são redes pré-treinadas em imagens de 224 × 224.

**Problemas encontrados e soluções.** No piloto, a validação travou perto de 10% enquanto o treino subia. A culpa era do momentum padrão do *Batch Normalization*, e baixá-lo para 0,9 resolveu (seção 3.3). O Keras 3 também falhava ao importar, porque tenta usar o TensorFlow por padrão e só o PyTorch estava instalado; o pacote `src` passou a escolher o *backend* disponível. No Windows, `cv2.imread` não abre arquivos com acentos no caminho, e a leitura passou a usar `cv2.imdecode`. Por fim, uma foto comum é muito diferente das imagens da base, e foi isso que levou à etapa de adaptação da seção 3.6.

**Limitações.**
- Três seeds por condição bastam para ver que a variação entre seeds é do tamanho da diferença entre as condições, mas deixam o intervalo de 95% largo, com cerca de ±0,5 ponto. Uma diferença real menor que isso passaria despercebida.
- A busca de hiperparâmetros usou no máximo 15 épocas e só a resolução de 28 × 28. Com tão poucas épocas, saem favorecidas as taxas de aprendizado maiores, que convergem mais rápido.
- Só a interpolação bicúbica foi avaliada. Uma super-resolução aprendida, como os modelos do módulo `dnn_superres` da OpenCV, poderia dar outro resultado.
- A adaptação de fotos supõe uma peça inteira, sozinha, sobre fundo liso. Peça clara em fundo claro, fundo com textura, sombra forte ou várias peças na mesma foto atrapalham a segmentação. As fotos reais e a webcam acertaram as peças, mas foram poucas (duas fotos e um tênis) para estimar uma acurácia fora da base.
- A rede sempre escolhe uma das 10 classes, mesmo diante de algo que não é roupa: a chave de carro virou bolsa com 98,4% de confiança. Um limiar de confiança, ou uma classe "desconhecido" treinada com outros objetos, atenuaria o problema.
- Na webcam, só o quadrado central do quadro é classificado, e uma peça maior que ele é cortada. Foi o que levou a primeira versão da rede a chamar de vestido a camiseta sem parte das mangas. E as capturas foram reavaliadas a partir de recortes das figuras salvas, com resolução menor que a do quadro original (seção 5.5).
- A confiança não é calibrada: os erros mais confiantes chegam perto de 100%. A probabilidade do *softmax* não é a chance de acerto, e quem mede o desempenho é a acurácia no teste.
- Parte dos erros entre peças de parte de cima vem de rótulos ambíguos do próprio Fashion-MNIST.

# 7 CONCLUSÃO

O grupo construiu em Python um classificador de peças de vestuário com CNN, que vai do pré-processamento e do *upscaling* bicúbico ao treino em GPU, à avaliação no teste oficial e à inferência em CPU com qualquer foto ou com a webcam.

As duas versões da rede superaram com folga o requisito de 80% de acurácia no teste, com 94,82% sem *upscaling* e 94,78% com *upscaling* nos modelos entregues (seed 42). Mantendo fixos a arquitetura, os dados e o protocolo de treino, e repetindo o treino com três seeds, a comparação mostrou que ampliar as imagens por interpolação bicúbica não trouxe ganho significativo (média de 94,59% contra 94,47% no teste) e deixou o treino cerca de 3 vezes mais lento. O mesmo resultado apareceu com a primeira versão da rede.

Na demonstração, a camiseta e o tênis foram reconhecidos em fotos reais e pela webcam. Uma chave de carro, porém, também saiu classificada como roupa, porque a rede não tem como responder "nenhuma das classes".

Como trabalhos futuros, sugere-se:
- repetir os treinos com mais seeds, para estreitar o intervalo da diferença;
- avaliar técnicas de super-resolução aprendidas;
- treinar com fotos reais ou com aumento de dados que imite fotos, para tornar a inferência mais robusta fora da base;
- rejeitar objetos fora das classes, com um limiar de confiança ou uma classe "desconhecido".

O código, os modelos treinados e os resultados estão disponíveis em <https://github.com/HeloisaBorn/trabalho-m3-pdi>.

# REFERÊNCIAS

BRADSKI, G. The OpenCV Library. *Dr. Dobb's Journal of Software Tools*, 2000.

CHOLLET, F. et al. *Keras*. 2015. Disponível em: <https://keras.io>.

IOFFE, S.; SZEGEDY, C. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. In: *International Conference on Machine Learning (ICML)*, 2015.

KINGMA, D. P.; BA, J. Adam: A Method for Stochastic Optimization. In: *International Conference on Learning Representations (ICLR)*, 2015.

McNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, v. 12, n. 2, p. 153-157, 1947.

OTSU, N. A Threshold Selection Method from Gray-Level Histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, v. 9, n. 1, p. 62-66, 1979.

VIEL, F. *Materiais de CNN da disciplina de Processamento de Imagens*. Disponível em: <https://github.com/VielF/ColabProjects/tree/main/IA>.

XIAO, H.; RASUL, K.; VOLLGRAF, R. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747, 2017.
