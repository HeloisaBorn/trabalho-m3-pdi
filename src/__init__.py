"""Pacote do trabalho M3.

O Keras 3 usa o TensorFlow como backend padrão. Os modelos foram treinados com
PyTorch, e o formato .keras roda em qualquer backend. Se KERAS_BACKEND não foi
definido e o TensorFlow não está instalado, escolhe o primeiro backend
disponível, para que `python -m src.avaliacao` funcione sem configuração extra.
"""

import os
from importlib.util import find_spec

if "KERAS_BACKEND" not in os.environ and find_spec("tensorflow") is None:
    for _backend in ("torch", "jax"):
        if find_spec(_backend) is not None:
            os.environ["KERAS_BACKEND"] = _backend
            break
