<!-- Rascunho da frente do João Paulo para o relatório M3. A numeração segue a da seção do Gustavo e é ajustada na consolidação.
     Fontes dos números: resultados/avaliacao/metricas.json, comparacao.csv, metricas_por_classe.csv e matriz_confusao_*.csv,
     gerados por `python -m src.avaliacao --cpu`. Se os checkpoints mudarem, rode de novo a avaliação, a inferência de exemplo
     e `python apresentacao/gerar_parte_joao.py`, e atualize esta seção. -->

### 2.4 Avaliação no teste e inferência — João Paulo

**Protocolo de avaliação.** Os dois checkpoints entregues pelo treinamento (`cnn_28.keras` e `cnn_56.keras`) são avaliados no conjunto de teste oficial do Fashion-MNIST, com 10.000 imagens e 1.000 por classe. Esse conjunto não participou do treino, da escolha de hiperparâmetros nem da seleção da melhor época. As imagens passam pela mesma função `preparar_imagens` usada no treino: normalização por 255 nas duas condições e ampliação bicúbica para 56 × 56 apenas na segunda. Assim, os dois modelos veem exatamente as mesmas imagens, na mesma ordem, e as diferenças de acerto vêm só da condição de upscaling.

**Métricas.** Para cada modelo são calculados:
- a acurácia de teste, com intervalo de 95% pela aproximação normal, $\hat p \pm 1{,}96\sqrt{\hat p(1-\hat p)/n}$;
- a matriz de confusão 10 × 10 (linhas = classe real, colunas = classe prevista);
- precisão, revocação e F1 por classe, e o F1 macro (média simples entre as classes);
- o tempo de inferência em CPU, para o teste inteiro em lotes de 256 e para uma imagem por vez (mediana de 50 predições), que é o cenário da demonstração.

**Comparação entre as condições.** Como os dois modelos são avaliados nas mesmas imagens, as duas acurácias não são independentes, e comparar os intervalos de 95% não é o teste adequado. Usamos o teste exato de McNemar, que considera apenas as imagens em que os modelos discordam: $b$ imagens em que só o modelo 28 × 28 acerta e $c$ em que só o 56 × 56 acerta. Se os dois tivessem o mesmo desempenho, cada discordância cairia para um lado com probabilidade 1/2, então $b \sim \text{Binomial}(b + c, 1/2)$. O p-valor bilateral é $\min\!\left(1,\ 2\sum_{k=0}^{\min(b,c)} \binom{b+c}{k} 2^{-(b+c)}\right)$.

**Inferência com uma imagem qualquer.** O enunciado prevê que a inferência seja testada com qualquer imagem durante a apresentação. Uma foto comum é muito diferente das imagens da base: é colorida, tem fundo claro, a peça aparece pequena e fora do centro e a resolução é alta. Por isso, `src/inferencia.py` reproduz os passos usados pelos autores na construção do Fashion-MNIST, que recortaram a peça, reduziram o lado maior para 28 pixels, centralizaram a imagem e inverteram as intensidades (Xiao, Rasul e Vollgraf, 2017). A função `adaptar_imagem` aplica, em ordem:

1. **Tons de cinza.** Converte BGR, BGRA (a transparência vira fundo branco), 16 bits ou ponto flutuante para cinza de 8 bits. Fotos maiores que 512 pixels são reduzidas com `INTER_AREA` antes das etapas seguintes.
2. **Inversão.** Na base, a peça é clara sobre fundo preto. Se a mediana de uma moldura de 5% da borda passa de 127, o fundo é claro e a imagem é invertida ($255 - I$). As opções `--inverter sim|nao` forçam a escolha.
3. **Segmentação da peça.** Suavização gaussiana 5 × 5 para reduzir o ruído do sensor, limiar de Otsu, abertura morfológica 3 × 3 para remover pontos isolados e fechamento com elemento elíptico proporcional ao tamanho da imagem para preencher furos. Componentes conexos com menos de 2% da área do maior são descartados.
4. **Fundo e contraste.** O nível do fundo é subtraído, a região fora da máscara (dilatada e suavizada, para não criar bordas duras) é zerada e o contraste é esticado para que o percentil 99 da peça chegue a 255.
5. **Recorte e redimensionamento.** A caixa delimitadora da máscara é centralizada num quadrado preto e reduzida para 28 × 28 com `INTER_AREA`, que calcula a média dos pixels de origem e evita *aliasing* na redução.

Imagens que já têm 28 × 28 e fundo escuro, como as do próprio teste, passam sem alteração. O resultado entra em `preparar_imagens`, exatamente como no treino, e cada modelo devolve as probabilidades das 10 classes. A figura de saída mostra a imagem de entrada, a segmentação, a entrada de cada modelo, a classe prevista e a **confiança da predição** (probabilidade da classe escolhida), além da **acurácia de cada modelo no teste**, lida de `resultados/avaliacao/metricas.json`. A confiança vale só para aquela imagem; a acurácia resume o desempenho do modelo nas 10.000 imagens de teste.

**Verificação da adaptação.** Fotos reais não têm rótulo, então a adaptação foi conferida com fotos simuladas. A função `simular_foto` pega uma imagem do teste, inverte suas intensidades, amplia a peça para 220 a 400 pixels, posiciona-a em lugar aleatório de um quadro 640 × 480 com fundo claro, gradiente de iluminação e ruído gaussiano. Uma amostra fixa de 1.000 imagens do teste (seed 42) é transformada, adaptada de volta e classificada. A figura `resultados/figuras/fotos_simuladas.png` mostra exemplos da foto simulada, da imagem recuperada e da original.

**Webcam (pontuação extra).** Com `--camera N`, a câmera é lida pela OpenCV e cada quadro é classificado ao vivo. Só o quadrado central do quadro é usado, marcado na tela, para ignorar o resto da cena. A tecla espaço salva a figura e `q` fecha a janela. A janela usa o Matplotlib porque a versão `opencv-python-headless` do projeto não tem `cv2.imshow`.

**Ambiente.** A avaliação e a inferência rodaram só em CPU (AMD Ryzen 7 5700), com Python 3.13.5, Keras 3.16.0 sobre PyTorch 2.15.0 (CPU), OpenCV 5.1.0 e NumPy 2.5.5. Os checkpoints foram treinados em GPU com outro ambiente, e o formato `.keras` carregou sem ajustes. Quando a variável `KERAS_BACKEND` não está definida e o TensorFlow não está instalado, `src/__init__.py` escolhe o PyTorch, porque o Keras 3 tenta o TensorFlow por padrão e falha na importação.

**Verificação do código.** O arquivo `tests/test_avaliacao_inferencia.py` tem 8 testes:
- matriz de confusão, precisão, revocação e F1 conferidos à mão num exemplo de três classes, incluindo uma classe nunca prevista (F1 zero, sem divisão por zero);
- o p-valor exato de McNemar com 1 contra 9 discordâncias ($2 \cdot 11/1024$), o caso sem discordâncias e um caso com 1.600 discordâncias, em que os inteiros grandes não podem estourar o ponto flutuante;
- o intervalo de 95% e a ordenação das principais confusões;
- a adaptação: uma imagem da base passa sem mudança; uma camiseta sintética fora do centro, em fundo claro ou escuro, sai com fundo preto, peça clara ocupando o lado maior e centralizada; inversão forçada, transparência, 16 bits e um canal;
- leitura de imagem com acentos no caminho (`cv2.imread` falha nesse caso no Windows, por isso o código usa `cv2.imdecode`);
- a classificação devolve uma distribuição de probabilidade nas duas resoluções.

Junto com os 5 testes do Gustavo, os 13 testes passam. O modo câmera foi exercitado com uma câmera simulada que devolve fotos sintéticas, mas não com uma webcam real.

### 3.y Código — avaliação e inferência

Teste exato de McNemar (`src/avaliacao.py`):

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

Núcleo da adaptação de uma foto ao formato da base (`src/inferencia.py`):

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
probs = modelo(preparar_imagens(entrada[None], tamanho), training=False)   # mesma função do treino
```

### 4.y Resultados no conjunto de teste

| Condição | Entrada | Acertos | Acurácia de teste | IC 95% | F1 macro | Acurácia de validação |
|---|---|---|---|---|---|---|
| Sem upscaling | 28 × 28 | 9.388 / 10.000 | **93,88%** | 93,41% a 94,35% | 0,9389 | 94,80% |
| Com upscaling (bicúbica) | 56 × 56 | 9.410 / 10.000 | **94,10%** | 93,64% a 94,56% | 0,9409 | 94,77% |

As duas versões superam com folga os 80% exigidos pelo enunciado. A acurácia de teste ficou cerca de 0,7 a 0,9 ponto abaixo da validação, uma queda pequena e esperada. A validação também foi usada para escolher a época e os hiperparâmetros, então tende a ser um pouco otimista.

**Comparação.** O modelo com upscaling acertou 22 imagens a mais: **+0,22 ponto percentual**. Os dois acertam 9.205 imagens e erram as mesmas 407. Nas 388 restantes eles discordam: 183 são acertadas só pelo modelo 28 × 28 e 205 só pelo 56 × 56. O teste exato de McNemar dá **p = 0,29**, ou seja, uma diferença desse tamanho aparece com frequência por acaso quando os modelos são equivalentes. Os dois dão a mesma resposta em 95,7% das imagens. Em conjunto com o empate na validação (94,80% contra 94,77%), a conclusão é que **o upscaling bicúbico não mudou a acurácia de forma detectável**.

**Custo.** O custo do upscaling, por outro lado, é claro. O treino levou 699 s contra 236 s (3,0 vezes mais). Na CPU, classificar o teste inteiro levou cerca de 12 s contra 3 s, e cada imagem isolada levou de 5 a 7 ms nos dois modelos. Para uma única imagem, o tempo é dominado pelo custo fixo de chamar a rede, e não pelo número de pixels. Os tempos variam alguns milissegundos entre execuções.

**Erros por classe.** As matrizes de confusão (`resultados/figuras/matrizes_confusao.png`) são muito parecidas nas duas condições. Os erros se concentram nas quatro peças de parte de cima: camiseta, pulôver, casaco e camisa respondem por 76% dos erros em 28 × 28 (466 de 612) e 78% em 56 × 56 (459 de 590).

| Classe | Revocação 28 × 28 | Revocação 56 × 56 | F1 28 × 28 | F1 56 × 56 |
|---|---|---|---|---|
| Camiseta | 88,7% | 88,2% | 0,892 | 0,894 |
| Calça | 98,8% | 98,3% | 0,992 | 0,990 |
| Pulôver | 89,3% | 90,5% | 0,916 | 0,916 |
| Vestido | 92,9% | 95,6% | 0,934 | 0,941 |
| Casaco | 93,4% | 93,1% | 0,908 | 0,919 |
| Sandália | 99,2% | 98,6% | 0,991 | 0,989 |
| Camisa | **82,0%** | **82,3%** | 0,813 | 0,825 |
| Tênis | 98,3% | 99,0% | 0,976 | 0,970 |
| Bolsa | 99,2% | 99,7% | 0,991 | 0,994 |
| Bota | 97,0% | 95,7% | 0,977 | 0,974 |

A classe **camisa** é a mais difícil nos dois modelos. As confusões mais frequentes são camiseta → camisa (83 e 81 imagens), camisa → camiseta (74 e 71) e camisa → casaco (50 e 51). Em 28 × 28, essas peças têm a mesma silhueta e se distinguem por gola, botões, mangas e textura, detalhes que ocupam poucos pixels. A interpolação bicúbica só estima pixels novos a partir dos vizinhos e não recupera esses detalhes. Calças, sandálias, bolsas e tênis passam de 98% porque têm formatos únicos. Os calçados se confundem principalmente entre si: bota → tênis (25 e 38) e tênis → bota (13 e 7).

As maiores variações por classe entre as condições foram vestido (+2,7 pontos com upscaling) e bota (−1,3 ponto). Com 1.000 imagens por classe, o erro padrão de cada revocação é de cerca de 0,5 a 1 ponto, e as variações se compensam no total. Por isso, elas não indicam uma vantagem consistente de uma resolução.

A figura `resultados/figuras/exemplos_erros.png` mostra os erros de maior confiança. Vários são ambíguos até para uma pessoa: uma regata rotulada como camiseta e prevista como vestido pelos dois modelos (#3531), uma sandália fechada prevista como tênis (#8532) e um tênis de cano alto previsto como bota (#2914). Parte do erro restante vem, portanto, dos limites da própria base.

### 4.z Inferência e demonstração

A inferência mostra na mesma figura a imagem de entrada, a segmentação, a entrada de cada modelo (28 × 28 e 56 × 56), a confiança por classe e a acurácia de teste de cada modelo, como exige o enunciado. Exemplos em `resultados/inferencia/`:
- `teste_0.png`: imagem 0 do teste (bota), classificada corretamente pelos dois modelos com confiança de 100,0%;
- `foto_simulada_calca.png`: uma calça em foto simulada, com fundo claro e peça fora do centro, classificada corretamente pelos dois modelos.

Nas 1.000 fotos simuladas, a acurácia foi de **91,6%** com o modelo 28 × 28 e **92,5%** com o 56 × 56. Nas mesmas 1.000 imagens originais, os valores são 93,5% e 94,3%. A adaptação custa menos de 2 pontos, e a imagem recuperada é visualmente quase igual à original. A perda vem principalmente de partes escuras da peça, como solas e estampas, que o limiar de Otsu pode tratar como fundo, e da reamostragem em duas etapas (ampliação e depois redução).

Pré-processamento e predição de uma foto levam de 20 a 35 ms em CPU com os dois modelos, rápido o bastante para a classificação ao vivo pela webcam.

### 5.5 Testes com fotos reais e webcam

Além das fotos simuladas, a inferência foi testada com duas fotos e com a webcam, em CPU. A primeira foto é uma camiseta preta fotografada com o celular sobre uma cama. A segunda é uma foto de produto de um tênis, obtida na internet, sobre fundo branco.

Na webcam (`python -m src.inferencia --camera 0 --cpu`) foram mostrados um tênis sobre uma cadeira de tela e, para testar um objeto fora das classes, uma chave de carro sobre uma mesa. Cada objeto teve três capturas.

| Imagem | Origem | Modelo 28 × 28 | Modelo 56 × 56 | Resultado |
|---|---|---|---|---|
| Camiseta preta sobre cama | foto do celular | Camiseta (68,6%) | Camiseta (71,2%) | correto |
| Tênis sobre fundo branco | foto de produto | Tênis (97,3%) | Tênis (85,5%) | correto |
| Tênis sobre cadeira (3 capturas) | webcam | Tênis (93,9% a 99,9%) | Tênis (99,3% a 99,8%) | correto |
| Chave de carro (3 capturas) | webcam | Pulôver (54,2% e 62,2%) e Casaco (61,2%) | Pulôver (49,1%) e Bolsa (62,2% e 95,3%) | fora das classes |

As peças reais foram reconhecidas nos dois modelos. Na foto da camiseta (`resultados/inferencia/imagem_teste.png`), a confiança foi menor que nas imagens da base, e a segunda classe mais provável foi camisa (29,4% no modelo 28 × 28). A segmentação incluiu parte da textura do lençol na borda esquerda, que aparece como pixels cinza na entrada 28 × 28.

Na webcam, o tênis foi classificado corretamente nas três capturas, com confiança acima de 93%, mesmo sobre o fundo com textura da cadeira (`resultados/inferencia/webcam_tenis.png`). O contraste entre o tênis e o fundo foi suficiente para o limiar de Otsu separar a peça.

A chave de carro (`resultados/inferencia/webcam_chave.png`) mostra uma limitação importante. A CNN só conhece as 10 classes do treino, e o *softmax* sempre distribui a probabilidade entre elas. Por isso, um objeto fora dessas classes sempre recebe uma resposta.

Nas três capturas, os modelos responderam pulôver, casaco ou bolsa, e o modelo 56 × 56 chegou a 95,3% de confiança para "bolsa". A confiança alta não indica que o objeto pertence a alguma classe conhecida. Um limiar de confiança ou uma classe "desconhecido", treinada com outros objetos, reduziria esse problema.

Outro cuidado vale para a webcam: só o quadrado central do quadro é classificado. Quando a mesma foto da camiseta foi passada pelo modo câmera, o quadrado cortou as mangas, e os dois modelos responderam vestido (70,6% e 74,5%). A peça precisa estar inteira dentro do quadrado.

### 5.x Discussão e limitações

- **Upscaling.** O upscaling bicúbico não melhorou a classificação. A diferença de +0,22 ponto no teste não é significativa (McNemar p = 0,29), e o treino ficou 3 vezes mais lento. A interpolação não cria informação nova, e a CNN com *Global Average Pooling* já extrai bem as formas das peças em 28 × 28. Uma super-resolução aprendida, como os modelos do módulo `dnn_superres` da OpenCV citados no enunciado, poderia ter outro efeito e não foi testada.
- **Uma execução por condição.** Cada modelo foi treinado com uma única seed. A variação entre seeds pode ser da mesma ordem que a diferença observada, e o McNemar só mede a incerteza do teste, não a do treino.
- **Fotos reais.** A adaptação supõe uma peça inteira, sozinha, sobre fundo liso. Peças claras sobre fundo claro, fundos com textura, sombras fortes ou várias peças na mesma foto prejudicam o limiar de Otsu. Nesses casos as opções `--inverter` ajudam, mas não resolvem tudo. As fotos simuladas medem a adaptação, mas não reproduzem iluminação, dobras e perspectiva de fotos reais. Os testes reais da seção 5.5 acertaram as peças, mas foram poucos para estimar uma acurácia fora da base.
- **Confiança alta não é garantia.** Os erros mais confiantes têm confiança perto de 100%. A probabilidade do *softmax* não é calibrada e não deve ser lida como chance de acerto. A medida de desempenho é a acurácia no teste.
- **Base.** Parte dos erros entre camisa, camiseta, pulôver e casaco vem de rótulos ambíguos do próprio Fashion-MNIST, o que limita a acurácia alcançável com qualquer modelo.

**Referência.** XIAO, H.; RASUL, K.; VOLLGRAF, R. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747, 2017.
