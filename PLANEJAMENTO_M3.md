# Planejamento da M3 — classificação de imagens

**Grupo** — Born, Gustavo e João Paulo
**Entrega e apresentação** — 07/12/2026. Prazo de envio às **18h50**, sem atraso. Apresentação de **7 a 10 minutos**.

## Requisitos do enunciado

- Entregar um sistema em Python que use uma CNN para classificar imagens de uma das três bases indicadas. As opções são [CIFAR-10](https://keras.io/api/datasets/cifar10/), [Fashion-MNIST](https://keras.io/api/datasets/fashion_mnist/) e [Malaria](https://www.tensorflow.org/datasets/catalog/malaria?hl=pt-br).
- Aplicar e justificar pelo menos um filtro ou pré-processamento. O enunciado permite OpenCV ou biblioteca equivalente.
- Escolher uma técnica de upscaling e comparar a acurácia de teste com e sem ampliação. Preservar a divisão oficial da base quando houver. Caso contrário, usar 80% para treino e 20% para teste.
- Exibir a imagem usada na inferência e informar a acurácia no conjunto de teste. Buscar **pelo menos 80% de acurácia** para a pontuação completa. Na apresentação, o professor pode testar a inferência com outra imagem.
- Postar relatório acadêmico em PDF, slides e código ou link do repositório/Colab na disciplina. Se o código for entregue via GitHub, o repositório deve estar público desde a entrega. Todos devem apresentar, conhecer a implementação inteira e responder às perguntas.

## Divisão de responsabilidades

| Responsável | Frente | O que faz | O que entrega |
|---|---|---|---|
| **Born** | **Dados, pré-processamento e upscaling** | Assume o tratamento das imagens, como na filtragem do M2. Carrega a base, fixa a divisão e os rótulos, escolhe e justifica um pré-processamento comum aos dois experimentos e aplica um upscaling moderado em apenas um deles. Confere dimensões e prepara pares visuais. Mantém o README e consolida o notebook final. | `src/dados.py`, `src/preprocessamento.py`, exemplos antes/depois, tabela com parâmetros e seções de método e slides da sua frente. |
| **Gustavo** | **CNN e treinamento** | Assume o algoritmo central, como em Watershed e SLIC no M2. Define uma arquitetura que aceite as duas resoluções, treina as duas versões com as mesmas regras de validação e seleção de pesos, acompanha as curvas e registra os resultados de treino. Usa validação para ajustar hiperparâmetros. | `src/modelo.py`, notebook de treino, dois checkpoints, curvas de aprendizagem e seções de arquitetura e treinamento no relatório e nos slides. |
| **João Paulo** | **Avaliação e inferência** | Assume o fluxo de validação e demonstração, com várias etapas encadeadas como em morfologia e contagem no M2. Carrega os dois checkpoints, calcula acurácia no mesmo teste, analisa a matriz de confusão e os erros por classe. Implementa a inferência para uma imagem escolhida na hora e testa a execução em CPU. Consolida o relatório com as contribuições do grupo. | `src/avaliacao.py`, `src/inferencia.py`, tabela comparativa, matrizes de confusão, demonstração e seções de resultados no relatório e nos slides. |

## Ordem de execução e integração

1. **Base adotada: Fashion-MNIST.** A preparação usa normalização por 255 nas duas condições e interpolação bicúbica de 28 × 28 para 56 × 56 na segunda. Mantém o teste oficial e separa 10% do treino para validação, com seed 42.
2. **Born → Gustavo e João Paulo** entrega uma função de pré-processamento reutilizável, a ordem dos rótulos, a divisão fixa e os parâmetros das duas resoluções. Reserva-se a validação dentro do conjunto de treino. Os exemplos avaliados no teste são os mesmos nos dois cenários.
3. **Gustavo → João Paulo** usa as duas versões preparadas pela Born para treinar a CNN e entrega os checkpoints com as configurações necessárias para carregá-los. Para comparar o upscaling, manter arquitetura, pré-processamento comum, divisões e protocolo de treinamento equivalentes. Registrar seed, resolução, configuração e tempo de cada execução.
4. **João Paulo → todos** entrega a tabela com acurácia de teste e diferença em pontos percentuais, as matrizes de confusão e exemplos de erros. Na demonstração, mostrar a imagem de entrada, a classe prevista e a acurácia do respectivo modelo no teste. Se exibirem um score para a imagem individual, identificar esse valor como confiança da predição.
5. **Todos** revisam o notebook integrado e o executam do início ao fim. Cada integrante produz o texto, as figuras e os slides da sua frente. O relatório deve incluir identificação do grupo e do trabalho, enunciado, contexto, desenvolvimento, trechos relevantes do código, resultados e discussão das limitações.

## Organização sugerida do repositório

- `src/` para preparação de dados, modelo, avaliação e inferência.
- `notebooks/` para o notebook final e os rascunhos individuais.
- `resultados/` para tabelas, figuras e instruções para obter os pesos usados na demonstração.
- `relatorio/` e `apresentacao/` para o PDF acadêmico e os slides.
- Uma branch por frente: `feat/dados-upscaling`, `feat/cnn` e `feat/avaliacao-inferencia`. Revisão por outro integrante antes de integrar. Born coordena as edições no notebook final.

## Cronograma proposto

| Data | Meta interna |
|---|---|
| **30/11** | Publicar o planejamento. Born entrega a preparação dos dados e os exemplos das duas resoluções. |
| **Até 01/12** | Gustavo monta a CNN e inicia os treinos com os dados preparados pela Born. |
| **Até 04/12** | Gustavo entrega os dois modelos treinados. João Paulo avalia as duas versões no teste oficial, prepara a inferência e reúne os resultados. |
| **05–06/12** | Integrar notebook, PDF e slides. Conferir acesso ao código e aos pesos e ensaiar usando uma imagem escolhida na hora. |
| **07/12 até 17h** | Meta interna para postar e conferir todos os materiais. Prazo oficial às **18h50**. |

**Roteiro de 9 minutos** — Born apresenta o problema, a base e o upscaling (2 min). Gustavo explica a CNN e como os dois modelos foram treinados (3 min). João Paulo compara a acurácia e os erros, demonstra a inferência e fecha com as limitações (4 min). O extra de classificar com a webcam fica a critério do grupo, após o fluxo obrigatório estar pronto.

## Referências

- Enunciado oficial Trabalho M3.pdf, fornecido na disciplina. A divisão de responsabilidades segue o planejamento do M2.
- [Materiais de CNN no GitHub do professor](https://github.com/VielF/ColabProjects/tree/main/IA), incluindo `Prática_CNN.ipynb` e `Pytorch_cifar10_tutorial_traduzido.ipynb`.
- [Página da disciplina no Notion](https://private-zinc-3e1.notion.site/Processamento-Digital-de-Imagens-42c3c2abd8654404b1a1e05d70fa5eb0). A consulta pelo conector não retornou acesso à página.
