"""Classifica uma imagem qualquer com os modelos treinados (frente do João Paulo).

Uma foto comum não se parece com o Fashion-MNIST, que tem a peça clara, centrada,
sobre fundo preto e em 28×28. `adaptar_imagem` reproduz os passos usados na
criação da base (recorte da peça, ajuste do lado maior para 28 pixels,
centralização e inversão das intensidades). Depois, a imagem passa pela mesma
`preparar_imagens` do treino, com ou sem upscaling.

Uso (na raiz do projeto):
    python -m src.inferencia foto.jpg           # foto qualquer, nos dois modelos
    python -m src.inferencia --teste 42         # imagem 42 do teste oficial
    python -m src.inferencia --camera 0         # extra: webcam ao vivo
Opções: --modelo 28|56|ambos  --inverter auto|sim|nao  --cpu  --saida fig.png  --nao-mostrar

A figura mostra a imagem usada na inferência, a classe prevista, a confiança da
predição e a acurácia de cada modelo no conjunto de teste (resultados/avaliacao/metricas.json).
"""

import argparse
import json
import os
import time
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .dados import CLASSES
from .preprocessamento import preparar_imagens

PASTA_MODELOS = Path("resultados/modelos")
METRICAS = Path("resultados/avaliacao/metricas.json")
PASTA_SAIDA = Path("resultados/inferencia")
LADO_TRABALHO = 512  # fotos maiores são reduzidas antes da segmentação


class Adaptacao(NamedTuple):
    entrada: np.ndarray        # uint8 (28, 28), no formato Fashion-MNIST
    cinza: np.ndarray          # tons de cinza já no sentido "peça clara, fundo escuro"
    mascara: np.ndarray        # uint8 0/255 da peça segmentada (mesmo tamanho de `cinza`)
    caixa: tuple[int, int, int, int]  # x, y, largura, altura do recorte em `cinza`
    invertida: bool


# ---------------------------------------------------------------- pré-processamento


def ler_imagem(caminho: str | Path) -> np.ndarray:
    """Lê com cv2.imdecode, que aceita caminhos com acentos no Windows (cv2.imread não).

    Formatos que a OpenCV não decodifica (AVIF, HEIC com plugin etc.) são lidos pelo
    Pillow e convertidos para BGR, a mesma ordem de canais da OpenCV.
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
    bruto = np.fromfile(str(caminho), dtype=np.uint8)
    imagem = cv2.imdecode(bruto, cv2.IMREAD_UNCHANGED) if bruto.size else None
    if imagem is None and bruto.size:
        try:
            from PIL import Image

            with Image.open(caminho) as foto:
                rgba = np.asarray(foto.convert("RGBA"))
            imagem = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        except Exception:
            imagem = None
    if imagem is None:
        raise ValueError(f"Não foi possível ler a imagem (formato não suportado ou arquivo corrompido): {caminho}")
    return imagem


def para_cinza(imagem: np.ndarray) -> np.ndarray:
    """Converte BGR, BGRA, cinza, 16 bits ou float para cinza uint8."""
    if imagem.dtype == np.uint16:
        imagem = (imagem / 257).round().astype(np.uint8)
    elif imagem.dtype != np.uint8:
        escala = 255 if float(np.nanmax(imagem)) <= 1 else 1
        imagem = np.clip(np.nan_to_num(imagem.astype(np.float32)) * escala, 0, 255).round().astype(np.uint8)
    if imagem.ndim == 3 and imagem.shape[2] == 1:
        imagem = imagem[..., 0]
    if imagem.ndim == 2:
        return imagem
    if imagem.shape[2] == 4:  # transparência vira fundo branco, como em fotos de catálogo
        alfa = imagem[..., 3:].astype(np.float32) / 255
        imagem = (imagem[..., :3].astype(np.float32) * alfa + 255 * (1 - alfa)).round().astype(np.uint8)
    return cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)


def nivel_borda(cinza: np.ndarray) -> float:
    """Mediana de uma moldura de 5% da imagem: estimativa do nível do fundo."""
    m = max(1, min(cinza.shape) // 20)
    moldura = np.concatenate([cinza[:m].ravel(), cinza[-m:].ravel(), cinza[:, :m].ravel(), cinza[:, -m:].ravel()])
    return float(np.median(moldura))


def segmentar(cinza: np.ndarray) -> np.ndarray:
    """Máscara da peça: suavização gaussiana, limiar de Otsu e morfologia.

    `cinza` já está com a peça clara. A abertura remove ruído isolado, o
    fechamento preenche furos e componentes menores que 2% do maior são
    descartados (sujeira, sombras pequenas).
    """
    lado = min(cinza.shape)
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)
    _, mascara = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, lado // 40 * 2 + 1),) * 2)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, pequeno)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, grande)
    n, rotulos, estatisticas, _ = cv2.connectedComponentsWithStats(mascara)
    if n <= 1:
        return np.full_like(cinza, 255)
    areas = estatisticas[1:, cv2.CC_STAT_AREA]
    manter = 1 + np.flatnonzero(areas >= 0.02 * areas.max())
    return np.where(np.isin(rotulos, manter), 255, 0).astype(np.uint8)


def adaptar_imagem(imagem: np.ndarray, inverter: str = "auto") -> Adaptacao:
    """Leva uma imagem qualquer ao formato do Fashion-MNIST (uint8 28×28, peça clara em fundo preto).

    inverter: "auto" inverte quando a borda é clara (peça escura sobre fundo
    claro, o caso típico de fotos); "sim" e "nao" forçam a escolha.
    """
    if inverter not in ("auto", "sim", "nao"):
        raise ValueError("inverter deve ser 'auto', 'sim' ou 'nao'.")
    cinza = para_cinza(imagem)
    if max(cinza.shape) > LADO_TRABALHO:
        escala = LADO_TRABALHO / max(cinza.shape)
        cinza = cv2.resize(cinza, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    invertida = inverter == "sim" or (inverter == "auto" and nivel_borda(cinza) > 127)
    if invertida:
        cinza = 255 - cinza

    altura, largura = cinza.shape
    if (altura, largura) == (28, 28):  # já está no formato da base: não recorta
        return Adaptacao(cinza.copy(), cinza, np.full_like(cinza, 255), (0, 0, 28, 28), invertida)

    mascara = segmentar(cinza)
    x, y, w, h = cv2.boundingRect(mascara)

    # Remove o nível do fundo, apaga o que está fora da peça (com borda suave) e
    # estica o contraste para que a peça ocupe a faixa 0–255, como na base.
    fundo = nivel_borda(cinza)
    peca = np.clip(cinza.astype(np.float32) - fundo, 0, None)
    raio = max(1, min(altura, largura) // 100)
    suave = cv2.GaussianBlur(cv2.dilate(mascara, np.ones((2 * raio + 1,) * 2, np.uint8)), (0, 0), raio)
    peca *= suave.astype(np.float32) / 255
    recorte = peca[y:y + h, x:x + w]
    topo = np.percentile(recorte[recorte > 0], 99) if np.any(recorte > 0) else 0
    recorte = np.clip(recorte * (255 / topo), 0, 255) if topo > 0 else recorte

    # Centraliza num quadrado (lado maior = 28 pixels depois da redução).
    lado = max(w, h)
    quadrado = np.zeros((lado, lado), np.float32)
    oy, ox = (lado - h) // 2, (lado - w) // 2
    quadrado[oy:oy + h, ox:ox + w] = recorte
    entrada = cv2.resize(quadrado, (28, 28), interpolation=cv2.INTER_AREA)
    return Adaptacao(np.clip(entrada, 0, 255).round().astype(np.uint8), cinza, mascara, (x, y, w, h), invertida)


# ---------------------------------------------------------------- modelos e predição


def carregar_modelos(tamanhos=(28, 56), pasta: str | Path = PASTA_MODELOS) -> dict:
    from .avaliacao import carregar_modelo

    return {t: carregar_modelo(t, pasta) for t in tamanhos}


def carregar_acuracias(caminho: str | Path = METRICAS) -> dict[int, float]:
    """Acurácia de teste de cada modelo, gravada por `python -m src.avaliacao`."""
    caminho = Path(caminho)
    if not caminho.exists():
        return {}
    metricas = json.loads(caminho.read_text(encoding="utf-8"))
    return {int(t): m["acuracia_teste"] for t, m in metricas["modelos"].items()}


def classificar(entrada: np.ndarray, modelos: dict) -> dict[int, np.ndarray]:
    """Probabilidades das 10 classes para uma imagem uint8 28×28, em cada modelo."""
    from .avaliacao import probabilidades

    return {t: probabilidades(m, preparar_imagens(entrada[None], t))[0] for t, m in modelos.items()}


# ---------------------------------------------------------------- exibição


def _pct(valor: float, casas: int = 1) -> str:
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def legenda_modelo(tamanho: int, acuracias: dict[int, float]) -> str:
    acc = acuracias.get(tamanho)
    teste = f"acurácia no teste {_pct(acc, 2)}" if acc is not None else "rode src.avaliacao para a acurácia"
    return f"Modelo {tamanho}×{tamanho} ({teste})"


def desenhar_barras(ax, probs: dict[int, np.ndarray], acuracias: dict[int, float]):
    ax.clear()
    posicoes = np.arange(len(CLASSES))
    altura = 0.8 / len(probs)
    for k, (tamanho, p) in enumerate(probs.items()):
        ax.barh(posicoes + (k - (len(probs) - 1) / 2) * altura, p * 100, height=altura,
                label=legenda_modelo(tamanho, acuracias))
    ax.set_yticks(posicoes, CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confiança da predição (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)


def titulo_resultado(probs: dict[int, np.ndarray], acuracias: dict[int, float], real: int | None = None) -> str:
    linhas = []
    for tamanho, p in probs.items():
        classe = int(p.argmax())
        linhas.append(f"{legenda_modelo(tamanho, acuracias)}: {CLASSES[classe]} — confiança {_pct(p[classe])}")
    if real is not None:
        linhas.append(f"Rótulo real: {CLASSES[real]}")
    return "\n".join(linhas)


def figura_resultado(original: np.ndarray, adaptacao: Adaptacao, probs: dict[int, np.ndarray],
                     acuracias: dict[int, float], real: int | None = None, nome: str = ""):
    """Imagem original, recorte segmentado, entradas do(s) modelo(s) e confianças por classe."""
    import matplotlib.pyplot as plt

    entradas = {t: preparar_imagens(adaptacao.entrada[None], t)[0, ..., 0] for t in probs}
    paineis = 2 + len(entradas)
    fig = plt.figure(figsize=(3.1 * paineis + 5.5, 5.0))
    grade = fig.add_gridspec(1, paineis + 2)

    ax = fig.add_subplot(grade[0, 0])
    if original.ndim == 3 and original.shape[2] >= 3 and original.dtype == np.uint8:
        ax.imshow(cv2.cvtColor(np.ascontiguousarray(original[..., :3]), cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(para_cinza(original), cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"Imagem de entrada\n{nome}" if nome else "Imagem de entrada", fontsize=9)
    ax.axis("off")

    ax = fig.add_subplot(grade[0, 1])
    contorno = cv2.cvtColor(adaptacao.cinza, cv2.COLOR_GRAY2RGB)
    x, y, w, h = adaptacao.caixa
    recortou = (w, h) != contorno.shape[1::-1]
    if recortou:
        espessura = max(1, min(contorno.shape[:2]) // 150)
        cv2.rectangle(contorno, (x, y), (x + w - 1, y + h - 1), (255, 60, 60), espessura)
    ax.imshow(contorno, interpolation="nearest")
    ax.set_title(("Segmentação" if recortou else "Já no formato da base\n(sem recorte)")
                 + (" (invertida)" if adaptacao.invertida else ""), fontsize=9)
    ax.axis("off")

    for k, (tamanho, entrada) in enumerate(entradas.items()):
        ax = fig.add_subplot(grade[0, 2 + k])
        ax.imshow(entrada, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Entrada do modelo\n{tamanho}×{tamanho}", fontsize=9)
        ax.axis("off")

    desenhar_barras(fig.add_subplot(grade[0, paineis:]), probs, acuracias)
    fig.suptitle(titulo_resultado(probs, acuracias, real), fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- webcam (pontuação extra)


def recorte_central(quadro: np.ndarray, fracao: float = 0.8) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Quadrado central onde o objeto deve ficar, para ignorar o resto da cena."""
    altura, largura = quadro.shape[:2]
    lado = int(min(altura, largura) * fracao)
    y, x = (altura - lado) // 2, (largura - lado) // 2
    return quadro[y:y + lado, x:x + lado], (x, y, lado)


def camera(indice: int, modelos: dict, acuracias: dict[int, float], inverter: str = "auto",
           pasta_saida: Path = PASTA_SAIDA):
    """Classificação ao vivo. Espaço salva a figura, q ou Esc fecha."""
    import matplotlib.pyplot as plt

    captura = cv2.VideoCapture(indice, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(indice)
    if not captura.isOpened():
        raise SystemExit(f"Não foi possível abrir a câmera {indice}.")
    estado = {"sair": False, "salvar": False}

    def tecla(evento):
        if evento.key in ("q", "escape"):
            estado["sair"] = True
        elif evento.key == " ":
            estado["salvar"] = True

    fig = plt.figure(figsize=(14, 5.4))
    # Colunas separadas o bastante para os nomes das classes não invadirem a entrada 28×28.
    grade = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1.5], wspace=0.45,
                             left=0.02, right=0.98, top=0.83, bottom=0.24)
    ax_camera, ax_entrada, ax_barras = (fig.add_subplot(grade[0, i]) for i in range(3))
    fig.canvas.mpl_connect("key_press_event", tecla)
    fig.canvas.mpl_connect("close_event", lambda _: estado.update(sair=True))
    imagem_camera = imagem_entrada = None
    print("Câmera aberta: centralize a peça no quadrado, de preferência sobre fundo liso. "
          "Espaço salva a figura; q ou Esc fecha.")
    try:
        while not estado["sair"]:
            ok, quadro = captura.read()
            if not ok:
                print("A câmera parou de enviar imagens.")
                break
            regiao, (x, y, lado) = recorte_central(quadro)
            adaptacao = adaptar_imagem(regiao, inverter)
            probs = classificar(adaptacao.entrada, modelos)
            vista = cv2.cvtColor(quadro, cv2.COLOR_BGR2RGB)
            cv2.rectangle(vista, (x, y), (x + lado, y + lado), (60, 220, 120), 2)
            if imagem_camera is None:
                imagem_camera = ax_camera.imshow(vista)
                imagem_entrada = ax_entrada.imshow(adaptacao.entrada, cmap="gray", vmin=0, vmax=255)
                for ax, titulo in ((ax_camera, "Câmera"), (ax_entrada, "Entrada 28×28")):
                    ax.set_title(titulo, fontsize=9)
                    ax.axis("off")
            else:
                imagem_camera.set_data(vista)
                imagem_entrada.set_data(adaptacao.entrada)
            desenhar_barras(ax_barras, probs, acuracias)
            fig.suptitle(titulo_resultado(probs, acuracias), fontsize=10)
            if estado["salvar"]:
                pasta_saida.mkdir(parents=True, exist_ok=True)
                destino = pasta_saida / f"camera_{time.strftime('%Y%m%d_%H%M%S')}.png"
                fig.savefig(destino, dpi=120)
                # O quadro original permite refazer a figura depois: python -m src.inferencia <quadro>.jpg
                cv2.imencode(".jpg", regiao)[1].tofile(str(destino.with_name(destino.stem + "_quadro.jpg")))
                print(f"Figura salva em {destino}: {titulo_resultado(probs, acuracias)}")
                estado["salvar"] = False
            plt.pause(0.03)
    finally:
        captura.release()
        plt.close(fig)


# ---------------------------------------------------------------- linha de comando


def main() -> None:
    parser = argparse.ArgumentParser(description="Classifica uma imagem com as CNNs treinadas no Fashion-MNIST.")
    origem = parser.add_mutually_exclusive_group(required=True)
    origem.add_argument("imagem", nargs="?", help="caminho de uma imagem (jpg, png, ...)")
    origem.add_argument("--teste", type=int, metavar="INDICE", help="usa a imagem INDICE do teste oficial (0–9999)")
    origem.add_argument("--camera", type=int, metavar="N", help="classifica ao vivo a câmera N (extra)")
    parser.add_argument("--modelo", choices=("28", "56", "ambos"), default="ambos")
    parser.add_argument("--inverter", choices=("auto", "sim", "nao"), default="auto")
    parser.add_argument("--modelos", default=str(PASTA_MODELOS), help="pasta dos checkpoints")
    parser.add_argument("--metricas", default=str(METRICAS))
    parser.add_argument("--saida", type=Path, help="arquivo da figura (padrão: resultados/inferencia/<nome>.png)")
    parser.add_argument("--nao-mostrar", action="store_true", help="só grava a figura, sem abrir a janela")
    parser.add_argument("--cpu", action="store_true", help="esconde a GPU (a demonstração roda em CPU)")
    args = parser.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # precisa vir antes de importar o Keras

    tamanhos = (28, 56) if args.modelo == "ambos" else (int(args.modelo),)
    modelos = carregar_modelos(tamanhos, args.modelos)
    acuracias = carregar_acuracias(args.metricas)
    if not acuracias:
        print(f"Aviso: {args.metricas} não existe. Rode `python -m src.avaliacao` para exibir a acurácia de teste.")

    if args.camera is not None:
        camera(args.camera, modelos, acuracias, args.inverter)
        return

    real = None
    if args.teste is not None:
        from .dados import carregar_fashion_mnist

        teste = carregar_fashion_mnist().teste
        if not 0 <= args.teste < len(teste.rotulos):
            parser.error(f"--teste deve estar entre 0 e {len(teste.rotulos) - 1}.")
        original, real, nome = teste.imagens[args.teste], int(teste.rotulos[args.teste]), f"teste_{args.teste}"
    else:
        try:
            original, nome = ler_imagem(args.imagem), Path(args.imagem).stem
        except (FileNotFoundError, ValueError) as erro:
            parser.error(f"{erro}. Caminhos com espaço precisam de aspas: \"fotos\\minha foto.jpg\".")

    inicio = time.perf_counter()
    adaptacao = adaptar_imagem(original, args.inverter)
    probs = classificar(adaptacao.entrada, modelos)
    tempo_ms = (time.perf_counter() - inicio) * 1000

    print(titulo_resultado(probs, acuracias, real))
    for tamanho, p in probs.items():
        top3 = ", ".join(f"{CLASSES[i]} {_pct(p[i])}" for i in np.argsort(p)[::-1][:3])
        print(f"  top 3 ({tamanho}×{tamanho}): {top3}")
    print(f"  pré-processamento + predição: {tempo_ms:.0f} ms")

    import matplotlib
    if args.nao_mostrar:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = figura_resultado(original, adaptacao, probs, acuracias, real, nome)
    destino = args.saida or PASTA_SAIDA / f"{nome}.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=130)
    print(f"Figura salva em {destino}")
    if not args.nao_mostrar:
        plt.show()


if __name__ == "__main__":
    main()
