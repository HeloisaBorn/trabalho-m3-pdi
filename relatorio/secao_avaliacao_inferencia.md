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

Junto com os 7 testes do Gustavo, os 15 testes passam. O modo câmera foi exercitado com uma câmera simulada que devolve fotos sintéticas, mas não com uma webcam real.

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
| Sem upscaling | 28 × 28 | 9.482 / 10.000 | **94,82%** | 94,39% a 95,25% | 0,9480 | 95,25% |
| Com upscaling (bicúbica) | 56 × 56 | 9.478 / 10.000 | **94,78%** | 94,34% a 95,22% | 0,9477 | 95,30% |

As duas versões superam com folga os 80% exigidos pelo enunciado. A acurácia de teste ficou cerca de 0,4 a 0,5 ponto abaixo da validação, uma queda pequena e esperada. A validação também foi usada para escolher a época e os hiperparâmetros, então tende a ser um pouco otimista. Os checkpoints avaliados são os da segunda versão da rede (64, 128 e 256 filtros, com *data augmentation*). A primeira versão tinha 93,88% e 94,10% no teste, então a acurácia subiu 0,94 ponto em 28 × 28 e 0,68 ponto em 56 × 56.

**Comparação.** O modelo sem upscaling acertou 4 imagens a mais: **−0,04 ponto percentual** para o upscaling. Os dois acertam 9.332 imagens e erram as mesmas 372. Nas 296 restantes eles discordam: 150 são acertadas só pelo modelo 28 × 28 e 146 só pelo 56 × 56. O teste exato de McNemar dá **p = 0,86**, ou seja, uma diferença desse tamanho aparece com frequência por acaso quando os modelos são equivalentes. Os dois dão a mesma resposta em 96,7% das imagens. Em conjunto com o empate na validação (95,25% contra 95,30%), a conclusão é que **o upscaling bicúbico não mudou a acurácia de forma detectável**. Na primeira versão da rede, a diferença tinha sido de +0,22 ponto (p = 0,29). O sinal mudou entre as versões, o que reforça que a diferença entre as condições é ruído.

**Custo.** O custo do upscaling, por outro lado, é claro. O treino levou 2.559 s contra 797 s (3,2 vezes mais). Na CPU, classificar o teste inteiro levou cerca de 38 s contra 10 s, e cada imagem isolada levou cerca de 15 ms contra 8 ms. Com a rede mais larga, o número de pixels passou a pesar também na predição de uma imagem só. Os tempos variam alguns milissegundos entre execuções.

**Erros por classe.** As matrizes de confusão (`resultados/figuras/matrizes_confusao.png`) são muito parecidas nas duas condições. Os erros se concentram nas quatro peças de parte de cima: camiseta, pulôver, casaco e camisa respondem por 76% dos erros em 28 × 28 (392 de 518) e 77% em 56 × 56 (402 de 522).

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

A classe **camisa** é a mais difícil nos dois modelos. As confusões mais frequentes são camisa → camiseta (72 e 80 imagens), camiseta → camisa (61 e 67) e camisa → casaco (47 e 38). Em 28 × 28, essas peças têm a mesma silhueta e se distinguem por gola, botões, mangas e textura, detalhes que ocupam poucos pixels. A interpolação bicúbica só estima pixels novos a partir dos vizinhos e não recupera esses detalhes. Calças, sandálias, bolsas e tênis passam de 98% porque têm formatos únicos. Os calçados se confundem principalmente entre si: bota → tênis (32 e 29) e tênis → bota (16 e 9).

As maiores variações por classe entre as condições foram tênis (+0,7 ponto com upscaling) e pulôver (−0,5 ponto). Com 1.000 imagens por classe, o erro padrão de cada revocação é de cerca de 0,5 a 1 ponto, então nenhuma variação vai além do ruído, e elas se compensam no total.

A figura `resultados/figuras/exemplos_erros.png` mostra os erros de maior confiança. Vários são ambíguos até para uma pessoa: uma regata rotulada como camiseta e prevista como vestido pelos dois modelos (#3531), uma calça de peça única prevista como vestido (#787) e uma sandália fechada prevista como tênis (#7779). Parte do erro restante vem, portanto, dos limites da própria base.

### 4.z Inferência e demonstração

A inferência mostra na mesma figura a imagem de entrada, a segmentação, a entrada de cada modelo (28 × 28 e 56 × 56), a confiança por classe e a acurácia de teste de cada modelo, como exige o enunciado. Exemplos em `resultados/inferencia/`:
- `teste_0.png`: imagem 0 do teste (bota), classificada corretamente pelos dois modelos com confiança de 100,0%;
- `foto_simulada_calca.png`: uma calça em foto simulada (imagem 2 do teste), com fundo claro e peça fora do centro, classificada corretamente pelos dois modelos com confiança de 100,0%.

Nas 1.000 fotos simuladas, a acurácia foi de **92,5%** com o modelo 28 × 28 e **92,7%** com o 56 × 56. Nas mesmas 1.000 imagens originais, os dois modelos acertam 95,7%. A adaptação custa cerca de 3 pontos, embora a imagem recuperada seja visualmente quase igual à original. A perda vem principalmente de partes escuras da peça, como solas e estampas, que o limiar de Otsu pode tratar como fundo, e da reamostragem em duas etapas (ampliação e depois redução).

Pré-processamento e predição de uma foto levam de 30 a 40 ms em CPU com os dois modelos, rápido o bastante para a classificação ao vivo pela webcam.

### 5.5 Testes com fotos reais e webcam

Além das fotos simuladas, a inferência foi testada com duas fotos e com a webcam, em CPU. A primeira foto é uma camiseta preta fotografada com o celular sobre uma cama. A segunda é uma foto de produto de um tênis, obtida na internet, sobre fundo branco.

Na webcam (`python -m src.inferencia --camera 0 --cpu`) foram mostrados um tênis sobre uma cadeira de tela e, para testar um objeto fora das classes, uma chave de carro sobre uma mesa. Foram salvas três capturas do tênis e duas da chave.

As capturas foram feitas com a primeira versão da rede, e os quadros originais da câmera não foram guardados. Para avaliar os modelos atuais, a região do quadrado verde foi recortada das figuras `camera_*.png` e classificada de novo, e as figuras foram regravadas. Esse recorte tem resolução menor que o quadro original. Para conferir o procedimento, os modelos da primeira versão foram aplicados às regiões recortadas e repetiram a classe original em 9 das 10 predições, com confiança a até 11 pontos da original.

| Imagem | Origem | Modelo 28 × 28 | Modelo 56 × 56 | Resultado |
|---|---|---|---|---|
| Camiseta preta sobre cama | foto do celular | Camiseta (99,8%) | Camiseta (97,2%) | correto |
| Tênis sobre fundo branco | foto de produto | Tênis (100,0%) | Tênis (100,0%) | correto |
| Tênis sobre cadeira (3 capturas) | webcam | Tênis (88,5% a 98,6%) | Tênis (99,7% a 99,9%) | correto |
| Chave de carro (2 capturas) | webcam | Vestido (56,9% e 48,0%) | Bolsa (98,4% e 94,5%) | fora das classes |

As peças reais foram reconhecidas nos dois modelos, com confiança bem maior que na primeira versão da rede, que dava 68,6% e 71,2% para a camiseta. Na foto da camiseta (`resultados/inferencia/imagem_teste.png`), a segunda classe mais provável foi camisa, com 0,1% no modelo 28 × 28 e 2,1% no 56 × 56. A segmentação incluiu parte da textura do lençol na borda esquerda, que aparece como pixels cinza na entrada 28 × 28.

Na webcam, o tênis foi classificado corretamente nas três capturas, mesmo sobre o fundo com textura da cadeira (`resultados/inferencia/webcam_tenis.png`). O modelo 56 × 56 ficou acima de 99% em todas, e o 28 × 28 entre 88,5% e 98,6%. O contraste entre o tênis e o fundo foi suficiente para o limiar de Otsu separar a peça.

A chave de carro (`resultados/inferencia/webcam_chave.png`) mostra uma limitação importante. A CNN só conhece as 10 classes do treino, e o *softmax* sempre distribui a probabilidade entre elas. Por isso, um objeto fora dessas classes sempre recebe uma resposta.

Nas duas capturas, o modelo 28 × 28 respondeu vestido, com confiança perto de 50%, e o 56 × 56 respondeu bolsa, com até 98,4% de confiança. A rede mais precisa no teste não ficou mais cautelosa com objetos desconhecidos. A confiança alta não indica que o objeto pertence a alguma classe conhecida. Um limiar de confiança ou uma classe "desconhecido", treinada com outros objetos, reduziria esse problema.

Outro cuidado vale para a webcam: só o quadrado central do quadro é classificado. Quando a mesma foto da camiseta foi passada pelo modo câmera, o quadrado cortou parte das mangas. A primeira versão da rede respondeu vestido (70,6% e 74,5%), e a atual ainda respondeu camiseta (99,9% e 98,9%). Mesmo assim, a peça deve ficar inteira dentro do quadrado.

### 5.x Discussão e limitações

- **Upscaling.** O upscaling bicúbico não melhorou a classificação. A diferença de −0,04 ponto no teste não é significativa (McNemar p = 0,86), e o treino ficou 3,2 vezes mais lento. Com a primeira versão da rede, a diferença foi de +0,22 ponto (p = 0,29), também sem significância. A interpolação não cria informação nova, e a CNN com *Global Average Pooling* já extrai bem as formas das peças em 28 × 28. Uma super-resolução aprendida, como os modelos do módulo `dnn_superres` da OpenCV citados no enunciado, poderia ter outro efeito e não foi testada.
- **Uma execução por condição.** Cada modelo foi treinado com uma única seed. A variação entre seeds pode ser da mesma ordem que a diferença observada, e o McNemar só mede a incerteza do teste, não a do treino.
- **Fotos reais.** A adaptação supõe uma peça inteira, sozinha, sobre fundo liso. Peças claras sobre fundo claro, fundos com textura, sombras fortes ou várias peças na mesma foto prejudicam o limiar de Otsu. Nesses casos as opções `--inverter` ajudam, mas não resolvem tudo. As fotos simuladas medem a adaptação, mas não reproduzem iluminação, dobras e perspectiva de fotos reais. Os testes reais da seção 5.5 acertaram as peças, mas foram poucos para estimar uma acurácia fora da base.
- **Webcam reavaliada a partir das figuras.** As capturas da webcam foram reclassificadas a partir de recortes das figuras salvas, com resolução menor que o quadro original da câmera.
- **Confiança alta não é garantia.** Os erros mais confiantes têm confiança perto de 100%. A probabilidade do *softmax* não é calibrada e não deve ser lida como chance de acerto. A medida de desempenho é a acurácia no teste.
- **Base.** Parte dos erros entre camisa, camiseta, pulôver e casaco vem de rótulos ambíguos do próprio Fashion-MNIST, o que limita a acurácia alcançável com qualquer modelo.

**Referência.** XIAO, H.; RASUL, K.; VOLLGRAF, R. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747, 2017.
