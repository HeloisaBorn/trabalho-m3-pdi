"""Carrega o Fashion-MNIST e define a divisão compartilhada pelas duas condições."""

import gzip
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.request import urlopen

import numpy as np

from .preprocessamento import preparar_imagens

CLASSES = (
    "Camiseta", "Calça", "Pulôver", "Vestido", "Casaco",
    "Sandália", "Camisa", "Tênis", "Bolsa", "Bota",
)
URL_BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


class Conjunto(NamedTuple):
    imagens: np.ndarray
    rotulos: np.ndarray


class Dados(NamedTuple):
    treino: Conjunto
    validacao: Conjunto
    teste: Conjunto


def _ler_idx(pasta: Path, nome: str, cabecalho: tuple[int, ...]) -> np.ndarray:
    caminho = pasta / nome
    baixar = not caminho.exists()
    if baixar:
        with urlopen(URL_BASE + nome, timeout=60) as resposta:
            comprimido = resposta.read()
    else:
        comprimido = caminho.read_bytes()

    dados = gzip.decompress(comprimido)
    inicio = len(cabecalho) * 4
    formato = cabecalho[1:]
    esperado = inicio + int(np.prod(formato))
    if len(dados) != esperado or tuple(np.frombuffer(dados[:inicio], dtype=">u4")) != cabecalho:
        raise ValueError(f"Arquivo Fashion-MNIST inválido: {caminho}")
    if baixar:
        pasta.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=pasta, delete=False) as arquivo:
            temporario = Path(arquivo.name)
            arquivo.write(comprimido)
        try:
            temporario.replace(caminho)
        finally:
            temporario.unlink(missing_ok=True)
    return np.frombuffer(dados, dtype=np.uint8, offset=inicio).reshape(formato)


def carregar_fashion_mnist(pasta: str | Path = "data/fashion-mnist") -> Dados:
    """Preserva o teste oficial e separa 10% do treino para validação."""
    pasta = Path(pasta)
    imagens = _ler_idx(pasta, "train-images-idx3-ubyte.gz", (2051, 60_000, 28, 28))
    rotulos = _ler_idx(pasta, "train-labels-idx1-ubyte.gz", (2049, 60_000))
    teste = Conjunto(
        _ler_idx(pasta, "t10k-images-idx3-ubyte.gz", (2051, 10_000, 28, 28)),
        _ler_idx(pasta, "t10k-labels-idx1-ubyte.gz", (2049, 10_000)),
    )
    indices = np.random.default_rng(42).permutation(len(imagens))
    validacao, treino = np.split(indices, [6_000])
    return Dados(Conjunto(imagens[treino], rotulos[treino]),
                 Conjunto(imagens[validacao], rotulos[validacao]), teste)


def preparar_conjunto(conjunto: Conjunto, tamanho: int) -> Conjunto:
    """Prepara uma divisão na resolução do modelo e conserva seus rótulos."""
    return Conjunto(preparar_imagens(conjunto.imagens, tamanho), conjunto.rotulos)
