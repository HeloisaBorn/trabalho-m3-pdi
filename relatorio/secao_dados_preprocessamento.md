## Base de imagens e preparação dos dados

O [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) contém 70.000 imagens de peças de vestuário em tons de cinza, distribuídas entre dez classes. Cada imagem tem 28 × 28 pixels. A divisão oficial de 60.000 imagens de treino e 10.000 de teste foi preservada. Dos 60.000 exemplos do treino oficial, uma permutação com seed 42 separou 6.000 para validação e manteve 54.000 para treino. Os mesmos exemplos e a mesma ordem são usados nas duas condições. O conjunto de teste fica reservado para a avaliação final.

As intensidades de 8 bits são convertidas para `float32` e divididas por 255. Esse pré-processamento coloca as entradas originais em [0, 1] e aplica a mesma escala a todas as divisões. A transformação independe de estatísticas do teste e mantém a relação entre os níveis de intensidade.

A condição de referência mantém 28 × 28 pixels. Na condição com upscaling, a interpolação bicúbica da OpenCV (`INTER_CUBIC`) dobra as duas dimensões depois da normalização, produzindo imagens de 56 × 56. Isso quadruplica a quantidade de pixels e permite testar se uma grade mais densa altera o desempenho da CNN. A bicúbica pode extrapolar [0, 1] perto de transições de intensidade. Esses valores são preservados na entrada da rede. O recorte para [0, 1] é usado apenas para exibir a figura.
