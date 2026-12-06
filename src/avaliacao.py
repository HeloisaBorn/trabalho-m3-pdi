"""Avalia os dois checkpoints no mesmo conjunto de teste (frente do João Paulo).

Carrega `cnn_28.keras` e `cnn_56.keras`, prepara as 10.000 imagens do teste
oficial nas duas resoluções com a mesma função usada no treino e calcula:

- acurácia de teste, intervalo de 95% e diferença em pontos percentuais;
- teste exato de McNemar sobre as imagens em que só um dos modelos acerta;
- matriz de confusão e precisão, revocação e F1 por classe;
- tempo de inferência (lote inteiro e uma imagem por vez).

Uso (na raiz do projeto): python -m src.avaliacao [--cpu]

Saídas em resultados/avaliacao/ (metricas.json, comparacao.csv,
metricas_por_classe.csv, matriz_confusao_<t>.csv e predicoes_teste.csv) e
figuras em resultados/figuras/.
"""

import argparse
import csv
import json
import math
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .dados import CLASSES, carregar_fashion_mnist
from .preprocessamento import preparar_imagens

TAMANHOS = (28, 56)
NOMES = {28: "Sem upscaling (28×28)", 56: "Com upscaling bicúbico (56×56)"}
PASTA_MODELOS = Path("resultados/modelos")
PASTA_AVALIACAO = Path("resultados/avaliacao")
PASTA_FIGURAS = Path("resultados/figuras")


# ---------------------------------------------------------------- métricas


def matriz_confusao(reais: np.ndarray, previstos: np.ndarray, n_classes: int = len(CLASSES)) -> np.ndarray:
    """Linhas = classe real, colunas = classe prevista."""
    matriz = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matriz, (np.asarray(reais), np.asarray(previstos)), 1)
    return matriz


def metricas_por_classe(matriz: np.ndarray) -> dict[str, np.ndarray]:
    """Precisão, revocação (acurácia da classe) e F1 a partir da matriz de confusão."""
    acertos = np.diag(matriz).astype(float)
    previstos, reais = matriz.sum(axis=0), matriz.sum(axis=1)
    zeros = np.zeros(len(matriz))
    precisao = np.divide(acertos, previstos, out=zeros.copy(), where=previstos > 0)
    revocacao = np.divide(acertos, reais, out=zeros.copy(), where=reais > 0)
    soma = precisao + revocacao
    f1 = np.divide(2 * precisao * revocacao, soma, out=zeros.copy(), where=soma > 0)
    return {"precisao": precisao, "revocacao": revocacao, "f1": f1, "suporte": reais}


def intervalo_95(acertos: int, total: int) -> tuple[float, float]:
    """Intervalo de 95% da acurácia pela aproximação normal."""
    p = acertos / total
    margem = 1.96 * math.sqrt(p * (1 - p) / total)
    return p - margem, p + margem


def mcnemar(acerta_a: np.ndarray, acerta_b: np.ndarray) -> dict[str, float]:
    """Teste exato de McNemar para dois classificadores avaliados nas mesmas imagens.

    Só as imagens em que os modelos discordam entram na conta: `so_a` acerta só
    o primeiro, `so_b` acerta só o segundo. Sob a hipótese de desempenho igual,
    cada discordância cai para um lado com probabilidade 1/2.
    """
    acerta_a, acerta_b = np.asarray(acerta_a, bool), np.asarray(acerta_b, bool)
    so_a = int(np.sum(acerta_a & ~acerta_b))
    so_b = int(np.sum(~acerta_a & acerta_b))
    n = so_a + so_b
    if n == 0:
        return {"so_a": 0, "so_b": 0, "p_valor": 1.0}
    cauda = sum(math.comb(n, k) for k in range(min(so_a, so_b) + 1))
    return {"so_a": so_a, "so_b": so_b, "p_valor": min(1.0, 2 * cauda / 2**n)}


def simular_foto(imagem: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Transforma uma imagem da base numa "foto" BGR 480×640: peça escura, ampliada e fora
    do centro, sobre fundo claro com gradiente de iluminação e ruído.

    Serve para medir se `src.inferencia.adaptar_imagem` devolve a imagem ao formato da
    base sem depender de fotos reais, que não têm rótulo.
    """
    altura, largura = 480, 640
    lado = int(rng.integers(220, 400))
    peca = cv2.resize(imagem, (lado, lado), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    y, x = int(rng.integers(0, altura - lado)), int(rng.integers(0, largura - lado))
    iluminacao = rng.uniform(190, 240) + np.linspace(-1, 1, largura)[None, :] * rng.uniform(-20, 20)
    foto = np.broadcast_to(iluminacao, (altura, largura)).copy()
    foto[y:y + lado, x:x + lado] *= 1 - 0.85 * np.clip(peca, 0, 1)
    foto += rng.normal(0, 5, foto.shape)
    return cv2.cvtColor(np.clip(foto, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def principais_confusoes(matriz: np.ndarray, quantidade: int = 5) -> list[dict]:
    """Pares (real → previsto) mais frequentes fora da diagonal."""
    fora = matriz.copy()
    np.fill_diagonal(fora, 0)
    ordem = np.argsort(fora, axis=None)[::-1][:quantidade]
    return [{"real": CLASSES[i], "previsto": CLASSES[j], "quantidade": int(fora[i, j])}
            for i, j in zip(*np.unravel_index(ordem, fora.shape)) if fora[i, j] > 0]


# ---------------------------------------------------------------- modelos


def carregar_modelo(tamanho: int, pasta: str | Path = PASTA_MODELOS):
    """Carrega o checkpoint de uma resolução e confere o formato de entrada."""
    from .modelo import criar_cnn

    caminho = Path(pasta) / f"cnn_{tamanho}.keras"
    if not caminho.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {caminho}")
    # Não usa keras.models.load_model: os .keras foram salvos com o Keras 3.15, cujo config traz
    # argumentos (input_axes no GlorotUniform, renorm no BatchNorm) que versões anteriores, como
    # a do Colab, recusam. Monta a mesma rede com criar_cnn e carrega só os pesos do arquivo;
    # se a arquitetura não bater, load_weights falha.
    with zipfile.ZipFile(caminho) as z:
        camadas = json.loads(z.read("config.json"))["config"]["layers"]
    filtros = [c["config"]["filters"] for c in camadas if c["class_name"] == "Conv2D"][::2]
    modelo = criar_cnn(tamanho, filtros=tuple(filtros))
    modelo.load_weights(caminho)
    if tuple(modelo.input_shape[1:]) != (tamanho, tamanho, 1):
        raise ValueError(f"{caminho} espera {modelo.input_shape[1:]}, e não {(tamanho, tamanho, 1)}.")
    return modelo


def probabilidades(modelo, x: np.ndarray) -> np.ndarray:
    """Probabilidades de um lote pequeno, sem o custo fixo de `predict` (uso na demonstração)."""
    import keras

    return np.asarray(keras.ops.convert_to_numpy(modelo(x, training=False)))


def medir_uma_imagem(modelo, x: np.ndarray, repeticoes: int = 50) -> float:
    """Mediana, em ms, de uma predição com uma imagem por vez (cenário da demonstração)."""
    probabilidades(modelo, x[:1])  # aquecimento
    tempos = []
    for i in range(repeticoes):
        inicio = time.perf_counter()
        probabilidades(modelo, x[i % len(x):i % len(x) + 1])
        tempos.append(time.perf_counter() - inicio)
    return float(np.median(tempos) * 1000)


def ler_config(tamanho: int, pasta: str | Path = PASTA_MODELOS) -> dict:
    caminho = Path(pasta) / f"cnn_{tamanho}_config.json"
    return json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {}


# ---------------------------------------------------------------- figuras


def _pct(valor: float, casas: int = 1) -> str:
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


def plotar_matrizes(matrizes: dict[int, np.ndarray], caminho: Path):
    """Matrizes lado a lado, coloridas pela fração de cada linha e anotadas com contagens."""
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(1, len(matrizes), figsize=(7.2 * len(matrizes), 6.4))
    for ax, (tamanho, matriz) in zip(np.atleast_1d(eixos), matrizes.items()):
        fracao = matriz / matriz.sum(axis=1, keepdims=True)
        ax.imshow(fracao, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(matriz)):
            for j in range(len(matriz)):
                if matriz[i, j]:
                    ax.text(j, i, matriz[i, j], ha="center", va="center", fontsize=8,
                            color="white" if fracao[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")
        acuracia = np.trace(matriz) / matriz.sum()
        ax.set_title(f"{NOMES[tamanho]}\nacurácia no teste: {_pct(acuracia, 2)}")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def plotar_acuracia_por_classe(por_classe: dict[int, dict], acuracias: dict[int, float], caminho: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.2))
    posicoes = np.arange(len(CLASSES))
    altura = 0.8 / len(por_classe)
    for k, (tamanho, metricas) in enumerate(por_classe.items()):
        barras = ax.barh(posicoes + (k - (len(por_classe) - 1) / 2) * altura, metricas["revocacao"] * 100,
                         height=altura, label=f"{NOMES[tamanho]} — geral {_pct(acuracias[tamanho], 2)}")
        ax.bar_label(barras, [f"{v * 100:.1f}".replace(".", ",") for v in metricas["revocacao"]],
                     padding=2, fontsize=8)
    ax.set_yticks(posicoes, CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(50, 104)
    ax.set_xlabel("Acurácia da classe no teste (revocação, %)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def plotar_erros(imagens: np.ndarray, reais: np.ndarray, resultados: dict[int, dict], caminho: Path,
                 por_linha: int = 5):
    """Uma linha por modelo com os erros de maior confiança (imagens originais 28×28)."""
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(len(resultados), por_linha, figsize=(1.9 * por_linha, 2.5 * len(resultados)))
    eixos = np.atleast_2d(eixos)
    for linha, (tamanho, r) in zip(eixos, resultados.items()):
        errados = np.flatnonzero(r["previstos"] != reais)
        confianca = r["probabilidades"][errados, r["previstos"][errados]]
        for ax, indice in zip(linha, errados[np.argsort(confianca)[::-1]]):
            ax.imshow(imagens[indice], cmap="gray", vmin=0, vmax=255)
            prevista = r["previstos"][indice]
            ax.set_title(f"#{indice}\nreal: {CLASSES[reais[indice]]}\nprev.: {CLASSES[prevista]} "
                         f"({_pct(r['probabilidades'][indice, prevista], 0)})", fontsize=8)
            ax.axis("off")
        linha[0].text(-0.35, 0.5, f"{tamanho}×{tamanho}", transform=linha[0].transAxes, rotation=90,
                      ha="center", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("Erros com maior confiança no conjunto de teste", fontsize=12)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def plotar_fotos_simuladas(fotos: list, adaptadas: np.ndarray, originais: np.ndarray, caminho: Path):
    """Foto simulada, imagem recuperada pela adaptação da inferência e original da base."""
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(3, len(fotos), figsize=(2.3 * len(fotos), 6.4))
    for coluna, foto, adaptada, original in zip(eixos.T, fotos, adaptadas, originais):
        coluna[0].imshow(cv2.cvtColor(foto, cv2.COLOR_BGR2RGB))
        coluna[1].imshow(adaptada, cmap="gray", vmin=0, vmax=255)
        coluna[2].imshow(original, cmap="gray", vmin=0, vmax=255)
        for ax in coluna:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, rotulo in zip(eixos[:, 0], ("Foto simulada", "Adaptada (28×28)", "Original da base")):
        ax.set_ylabel(rotulo, fontsize=10)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- fluxo principal


def _escrever_csv(caminho: Path, linhas: list[dict]):
    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)


def avaliar(pasta_modelos=PASTA_MODELOS, pasta_dados="data/fashion-mnist", saida=PASTA_AVALIACAO,
            figuras=PASTA_FIGURAS, tamanhos=TAMANHOS, n_fotos: int = 1000) -> dict:
    """Avalia os checkpoints no teste oficial, grava tabelas e figuras e devolve o resumo."""
    import keras

    from .modelo import dispositivo

    saida, figuras = Path(saida), Path(figuras)
    saida.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    teste = carregar_fashion_mnist(pasta_dados).teste
    reais = teste.rotulos.astype(np.int64)

    # Fotos simuladas a partir de uma amostra fixa do teste, para conferir a adaptação da inferência.
    from .inferencia import adaptar_imagem

    rng = np.random.default_rng(42)
    amostra = np.sort(rng.choice(len(reais), n_fotos, replace=False))
    fotos = [simular_foto(teste.imagens[i], rng) for i in amostra]
    adaptadas = np.stack([adaptar_imagem(foto).entrada for foto in fotos])
    plotar_fotos_simuladas(fotos[:6], adaptadas[:6], teste.imagens[amostra[:6]], figuras / "fotos_simuladas.png")

    resultados = {}
    for tamanho in tamanhos:
        modelo = carregar_modelo(tamanho, pasta_modelos)
        x = preparar_imagens(teste.imagens, tamanho)
        inicio = time.perf_counter()
        probs = np.asarray(modelo.predict(x, batch_size=256, verbose=0))
        tempo_lote = time.perf_counter() - inicio
        previstos_fotos = np.asarray(modelo.predict(preparar_imagens(adaptadas, tamanho), batch_size=256,
                                                    verbose=0)).argmax(axis=1)
        resultados[tamanho] = {
            "probabilidades": probs, "previstos": probs.argmax(axis=1),
            "tempo_teste_s": tempo_lote, "ms_por_imagem": medir_uma_imagem(modelo, x),
            "config": ler_config(tamanho, pasta_modelos), "parametros": modelo.count_params(),
            "acuracia_fotos": float(np.mean(previstos_fotos == reais[amostra])),
            "acuracia_amostra": float(np.mean(probs.argmax(axis=1)[amostra] == reais[amostra])),
        }
        print(f"{NOMES[tamanho]}: acurácia {np.mean(resultados[tamanho]['previstos'] == reais):.4f}"
              f" ({tempo_lote:.1f} s para {len(reais)} imagens)")
        del x

    matrizes, por_classe, acuracias, resumo_modelos = {}, {}, {}, {}
    for tamanho, r in resultados.items():
        acertos = int(np.sum(r["previstos"] == reais))
        matrizes[tamanho] = matriz_confusao(reais, r["previstos"])
        por_classe[tamanho] = metricas_por_classe(matrizes[tamanho])
        acuracias[tamanho] = acertos / len(reais)
        inferior, superior = intervalo_95(acertos, len(reais))
        resumo_modelos[str(tamanho)] = {
            "condicao": NOMES[tamanho], "entrada": f"{tamanho}x{tamanho}x1",
            "acertos": acertos, "total": len(reais), "acuracia_teste": acuracias[tamanho],
            "ic95": [inferior, superior], "acuracia_validacao": r["config"].get("acc_val_melhor"),
            "f1_macro": float(por_classe[tamanho]["f1"].mean()),
            "parametros": r["parametros"], "tempo_treino_s": r["config"].get("tempo_s"),
            "tempo_teste_s": round(r["tempo_teste_s"], 2), "ms_por_imagem": round(r["ms_por_imagem"], 2),
            "n_fotos_simuladas": n_fotos, "acuracia_fotos_simuladas": r["acuracia_fotos"],
            "acuracia_mesma_amostra_original": r["acuracia_amostra"],
            "principais_confusoes": principais_confusoes(matrizes[tamanho]),
        }
        np.savetxt(saida / f"matriz_confusao_{tamanho}.csv", matrizes[tamanho], fmt="%d", delimiter=",",
                   header=",".join(CLASSES), comments="", encoding="utf-8")

    resumo = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "backend": keras.backend.backend(), "dispositivo": dispositivo(),
        "n_teste": len(reais), "classes": list(CLASSES), "modelos": resumo_modelos,
    }
    if len(resultados) == 2:
        a, b = tamanhos
        acerta = {t: resultados[t]["previstos"] == reais for t in tamanhos}
        teste_mcnemar = mcnemar(acerta[a], acerta[b])
        resumo["comparacao"] = {
            "diferenca_pp": (acuracias[b] - acuracias[a]) * 100,
            f"so_{a}_acerta": teste_mcnemar["so_a"], f"so_{b}_acerta": teste_mcnemar["so_b"],
            "ambos_acertam": int(np.sum(acerta[a] & acerta[b])),
            "ambos_erram": int(np.sum(~acerta[a] & ~acerta[b])),
            "mesma_previsao": float(np.mean(resultados[a]["previstos"] == resultados[b]["previstos"])),
            "p_valor_mcnemar": teste_mcnemar["p_valor"],
        }
    (saida / "metricas.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    _escrever_csv(saida / "comparacao.csv", [
        {k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items() if k not in ("ic95", "principais_confusoes")}
        | {"ic95_inferior": round(m["ic95"][0], 6), "ic95_superior": round(m["ic95"][1], 6)}
        for m in resumo_modelos.values()])
    _escrever_csv(saida / "metricas_por_classe.csv", [
        {"classe": classe, "suporte": int(por_classe[tamanhos[0]]["suporte"][i])}
        | {f"{nome}_{t}": round(float(por_classe[t][nome][i]), 4)
           for t in tamanhos for nome in ("precisao", "revocacao", "f1")}
        for i, classe in enumerate(CLASSES)])
    _escrever_csv(saida / "predicoes_teste.csv", [
        {"indice": i, "real": int(reais[i])}
        | {campo: valor for t in tamanhos for campo, valor in (
            (f"previsto_{t}", int(resultados[t]["previstos"][i])),
            (f"confianca_{t}", round(float(resultados[t]["probabilidades"][i].max()), 4)))}
        for i in range(len(reais))])

    plotar_matrizes(matrizes, figuras / "matrizes_confusao.png")
    plotar_acuracia_por_classe(por_classe, acuracias, figuras / "acuracia_por_classe.png")
    plotar_erros(teste.imagens, reais, resultados, figuras / "exemplos_erros.png")
    return resumo


def imprimir_resumo(resumo: dict):
    print(f"\nTeste oficial: {resumo['n_teste']} imagens | backend {resumo['backend']} | {resumo['dispositivo']}")
    print(f"{'Condição':34} {'Acurácia':>9} {'IC 95%':>17} {'F1 macro':>9} {'ms/img':>7}")
    for m in resumo["modelos"].values():
        print(f"{m['condicao']:34} {m['acuracia_teste'] * 100:8.2f}% "
              f"{m['ic95'][0] * 100:7.2f}–{m['ic95'][1] * 100:6.2f}% {m['f1_macro']:9.4f} {m['ms_por_imagem']:7.2f}")
    if "comparacao" in resumo:
        c = resumo["comparacao"]
        print(f"Diferença (56 − 28): {c['diferenca_pp']:+.2f} p.p. | só 28 acerta: {c['so_28_acerta']} | "
              f"só 56 acerta: {c['so_56_acerta']} | McNemar p = {c['p_valor_mcnemar']:.3f}")
    for tamanho, m in resumo["modelos"].items():
        print(f"Fotos simuladas {tamanho}×{tamanho}: {m['acuracia_fotos_simuladas'] * 100:.2f}% em "
              f"{m['n_fotos_simuladas']} (as mesmas imagens originais: {m['acuracia_mesma_amostra_original'] * 100:.2f}%)")
    for tamanho, m in resumo["modelos"].items():
        confusoes = ", ".join(f"{c['real']}→{c['previsto']} ({c['quantidade']})" for c in m["principais_confusoes"][:3])
        print(f"Principais confusões {tamanho}×{tamanho}: {confusoes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia os dois checkpoints no teste oficial do Fashion-MNIST.")
    parser.add_argument("--modelos", default=str(PASTA_MODELOS))
    parser.add_argument("--dados", default="data/fashion-mnist")
    parser.add_argument("--saida", default=str(PASTA_AVALIACAO))
    parser.add_argument("--figuras", default=str(PASTA_FIGURAS))
    parser.add_argument("--cpu", action="store_true", help="esconde a GPU para medir a execução em CPU")
    args = parser.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # precisa vir antes de importar o Keras
    resumo = avaliar(args.modelos, args.dados, args.saida, args.figuras)
    imprimir_resumo(resumo)
    print(f"\nTabelas em {args.saida}/ e figuras em {args.figuras}/.")


if __name__ == "__main__":
    main()
