"""Fase 0 — metadados dos vídeos de entrada e quadros de amostra.

Responsável: Júlia.

Lê cada vídeo do começo ao fim com o OpenCV (o mesmo leitor do main.py) e
levanta fps, nº de quadros, resolução e duração. Salva uma tabela em
results/metadados_videos.csv e alguns quadros de amostra em results/amostras/.

Uso:
    python src/inspecionar_videos.py                      # todos os vídeos de data/
    python src/inspecionar_videos.py data/video1.MP4 [--amostras 5]

Por que ler o vídeo inteiro em vez de confiar no cabeçalho: os MP4 do
enunciado têm uma lista de edição (elst) que esconde quadros do começo: 30 no
video1 (1,001 s) e 6 no video2 (0,2 s). O FFmpeg, e portanto o OpenCV, respeita
a lista e entrega 675 e 360 quadros, mas CAP_PROP_FRAME_COUNT conta também os
escondidos (705 e 366). A tabela traz as duas versões, a do cabeçalho e a
medida nos quadros entregues, e a diferença em `quadros_ocultos`. O k do
projeto é o do OpenCV (ver CONVENCOES.md).

Já o CAP_PROP_FPS é nº de amostras × escala de tempo ÷ soma das durações na
tabela stts do MP4. No video1 a última amostra dura 480 ticks (16 ms) em vez de
1001, a soma dá 23,506 s (17 ms a menos que 705 quadros a 30000/1001) e a conta
dá 29,992. No video2 todas as amostras têm 1001 ticks e sai 29,970, mesmo com a
lista de edição. A taxa real dos dois é 30000/1001.

Ao ler, o script confere se todo quadro tem LARGURA_ORIGINAL × ALTURA_ORIGINAL,
a resolução em que a H_L vale, e falha se não tiver.
"""

from __future__ import annotations

import argparse
import glob
import os
import time
import warnings

import cv2
import numpy as np
import pandas as pd

# a função é importada com outro nome porque fps_medido é o nome da coluna
from convencoes import ALTURA_ORIGINAL, LARGURA_ORIGINAL, fps_medido as calcular_fps_medido

# Quantos quadros de amostra salvar por vídeo, igualmente espaçados do primeiro
# ao último: 3 dá início, meio e fim, o suficiente para ver iluminação, o
# marcador e a cruz do piso antes de escolher a segmentação.
N_AMOSTRAS = 3

# JPEG com qualidade alta: um PNG 4K tem ~15 MB e as amostras são só para olhar.
# Não usar estas amostras para calibrar os limiares de cor: o JPEG comprime a
# cor de novo (o vermelho é o que mais perde); para isso, ler o quadro direto
# do vídeo.
QUALIDADE_JPEG = 95

PASTA_VIDEOS = "data"
PASTA_SAIDA = "results"
EXTENSOES_VIDEO = (".mp4", ".mov", ".avi")

COLUNAS_METADADOS = [
    "video",              # str   nome do arquivo sem extensão (igual à coluna `video` do CSV de pose)
    "arquivo",            # str   caminho do arquivo lido
    "largura_px",         # int   largura do quadro decodificado (px)
    "altura_px",          # int   altura do quadro decodificado (px)
    "n_quadros",          # int   quadros realmente decodificados (k vai de 0 a n_quadros − 1)
    "n_quadros_cabecalho",  # int CAP_PROP_FRAME_COUNT (inclui os quadros escondidos pela lista de edição)
    "quadros_ocultos",    # int   n_quadros_cabecalho − n_quadros: quadros que a lista de edição (elst) do MP4 esconde
    "fps_cabecalho",      # float CAP_PROP_FPS; não usar em t_s (ver convencoes.fps_medido)
    "fps_medido",         # float (n_quadros − 1) / (tempo do último − do primeiro quadro), pelos timestamps
    "duracao_s",          # float n_quadros / fps_medido (s)
    "ms_leitura_quadro",  # float tempo médio só para decodificar um quadro (ms); depende da máquina
]


def listar_videos(pasta: str = PASTA_VIDEOS) -> list[str]:
    """Caminhos dos vídeos em `pasta`, em ordem alfabética (extensão sem diferenciar maiúsculas)."""
    arquivos = glob.glob(os.path.join(pasta, "*"))
    return sorted(a for a in arquivos if a.lower().endswith(EXTENSOES_VIDEO))


def nome_video(caminho: str) -> str:
    """Nome do vídeo sem pasta e sem extensão, ex.: data/video1.MP4 -> video1."""
    return os.path.splitext(os.path.basename(caminho))[0]


def indices_amostra(n_quadros: int, n_amostras: int = N_AMOSTRAS) -> list[int]:
    """Índices k igualmente espaçados de 0 a n_quadros − 1, sem repetição."""
    if n_quadros <= 0 or n_amostras <= 0:
        return []
    return sorted(set(np.linspace(0, n_quadros - 1, n_amostras).round().astype(int).tolist()))


def inspecionar(caminho: str, largura_esperada: int = LARGURA_ORIGINAL,
                altura_esperada: int = ALTURA_ORIGINAL) -> dict:
    """Lê o vídeo inteiro e devolve uma linha com as colunas de COLUNAS_METADADOS.

    Entrada: caminho do vídeo e a resolução esperada (px). Saída: dict (tempos
    em s, taxas em quadros/s, tamanhos em px). Levanta ValueError se algum
    quadro vier com outra resolução, porque a H_L só vale em 3840 × 2160.
    """
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise FileNotFoundError(caminho)
    fps_cabecalho = cap.get(cv2.CAP_PROP_FPS)
    n_cabecalho = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    n, largura, altura, t_primeiro_ms, t_ultimo_ms = 0, 0, 0, 0.0, 0.0
    t0 = time.perf_counter()
    while True:
        ok, quadro = cap.read()
        if not ok:
            break
        altura, largura = quadro.shape[:2]
        if (largura, altura) != (largura_esperada, altura_esperada):
            cap.release()
            raise ValueError(
                f"{caminho}: quadro k={n} com {largura} × {altura} px; "
                f"esperado {largura_esperada} × {altura_esperada} px")
        t_ultimo_ms = cap.get(cv2.CAP_PROP_POS_MSEC)  # timestamp do quadro recém-lido
        if n == 0:
            t_primeiro_ms = t_ultimo_ms
        n += 1
    tempo_leitura = time.perf_counter() - t0
    cap.release()

    if n == 0:
        raise ValueError(f"Nenhum quadro lido de {caminho}")
    # Com 1 quadro não há intervalo para medir; cai no valor do cabeçalho.
    fps_medido = calcular_fps_medido(n, t_primeiro_ms, t_ultimo_ms, fps_cabecalho)

    return {
        "video": nome_video(caminho),
        "arquivo": caminho,
        "largura_px": int(largura),
        "altura_px": int(altura),
        "n_quadros": n,
        "n_quadros_cabecalho": n_cabecalho,
        "quadros_ocultos": n_cabecalho - n,
        "fps_cabecalho": fps_cabecalho,
        "fps_medido": fps_medido,
        "duracao_s": n / fps_medido,
        "ms_leitura_quadro": 1000 * tempo_leitura / n,
    }


def salvar_amostras(caminho: str, indices: list[int], pasta: str) -> list[str]:
    """Salva os quadros de índice `indices` como JPEG em `pasta`.

    Lê o vídeo em sequência (sem seek, que é impreciso em HEVC) para que o
    quadro k salvo seja o mesmo k que o main.py processa.
    Saída: caminhos dos arquivos gravados, ex.: results/amostras/video1_k0337.jpg.
    Avisa se o vídeo acabar antes de algum índice pedido.
    """
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise FileNotFoundError(caminho)
    os.makedirs(pasta, exist_ok=True)
    faltam, salvos = set(indices), []
    k = 0
    while faltam:
        ok, quadro = cap.read()
        if not ok:
            break
        if k in faltam:
            destino = os.path.join(pasta, f"{nome_video(caminho)}_k{k:04d}.jpg")
            cv2.imwrite(destino, quadro, [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG])
            salvos.append(destino)
            faltam.discard(k)
        k += 1
    cap.release()
    if faltam:
        warnings.warn(f"{caminho}: vídeo acabou em k={k - 1}; amostras não salvas: {sorted(faltam)}")
    return salvos


def tabela_markdown(df: pd.DataFrame) -> str:
    """Tabela resumida para colar no relatório ou no PR."""
    linhas = [
        "| Vídeo | Resolução (px) | Quadros lidos (cabeçalho) | Quadros ocultos | fps medido (cabeçalho) | Duração (s) | Leitura (ms/quadro) |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        linhas.append(
            f"| {r.video} | {r.largura_px} × {r.altura_px} | {r.n_quadros} ({r.n_quadros_cabecalho}) | {r.quadros_ocultos} "
            f"| {r.fps_medido:.3f} ({r.fps_cabecalho:.3f}) | {r.duracao_s:.2f} | {r.ms_leitura_quadro:.1f} |"
        )
    return "\n".join(linhas)


def main(videos: list[str], n_amostras: int = N_AMOSTRAS, saida: str = PASTA_SAIDA) -> pd.DataFrame:
    linhas = []
    for caminho in videos:
        meta = inspecionar(caminho)
        linhas.append(meta)
        salvos = salvar_amostras(caminho, indices_amostra(meta["n_quadros"], n_amostras),
                                 os.path.join(saida, "amostras"))
        print(f"{meta['video']}: {meta['n_quadros']} quadros, amostras em {', '.join(salvos)}")

    df = pd.DataFrame(linhas, columns=COLUNAS_METADADOS)
    os.makedirs(saida, exist_ok=True)
    destino = os.path.join(saida, "metadados_videos.csv")
    df.to_csv(destino, index=False, float_format="%.6f", encoding="utf-8")
    print(f"\nTabela em {destino}\n")
    print(tabela_markdown(df))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help=f"vídeos a inspecionar (padrão: todos de {PASTA_VIDEOS}/)")
    ap.add_argument("--amostras", type=int, default=N_AMOSTRAS, help="quadros de amostra por vídeo")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit(f"Nenhum vídeo encontrado em {PASTA_VIDEOS}/")
    main(videos, a.amostras, a.saida)
