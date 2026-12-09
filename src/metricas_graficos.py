"""Etapa 6 — métricas e figuras de cada vídeo, prontas para o relatório.

Uso:
    python src/csv_ficticio.py                    # dados de teste (results/ficticio_*)
    python src/metricas_graficos.py ficticio
    python src/metricas_graficos.py video1 video2  # depois de rodar o main.py

Para cada vídeo, lê results/<video>_pose.csv e, se existirem, o ground truth
(data/ground_truth/<video>_gt.csv, ou results/<video>_gt.csv para o fictício)
e os tempos por quadro (results/<video>_tempos.csv). Imprime uma tabela em
Markdown (com uma linha "todos" quando há mais de um vídeo: é dela que sai o
limite da taxa de seleções incorretas que o relatório cita) e os quadros com
seleção incorreta. Grava a tabela em results/metricas.csv e as figuras em
results/figuras/ (graficos.salvar_figuras).
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")   # só grava arquivos; não abre janela

import pandas as pd  # noqa: E402

import avaliacao  # noqa: E402
import graficos  # noqa: E402
import io_csv  # noqa: E402
import rotular_gt  # noqa: E402
from convencoes import caminho_csv  # noqa: E402

CAMINHO_TABELA = "results/metricas.csv"

# (chave do resumo, título da coluna, formato); "—" quando falta o dado
COLUNAS_TABELA = [
    ("video", "Vídeo", "{}"),
    ("quadros", "Quadros", "{}"),
    ("taxa_validos", "Válidos", "{:.1%}"),
    ("trechos", "Trechos", "{}"),
    ("maior_lacuna", "Maior lacuna (q.)", "{}"),
    ("saltos_psi", "Saltos ψ > 90°", "{}"),
    ("incorretas", "Seleções incorretas", "{}"),
    ("amostra", "Amostra sistemática", "{}"),
    ("limite_incorretas", "Taxa máx. (95%)", "{:.1%}"),
    ("perdidas", "Perdidos", "{}"),
    ("falsos_positivos", "Falsos positivos", "{}"),
    ("erro_px_mediana", "Erro centroide, mediana (px)", "{:.1f}"),
    ("psi_mediana_graus", "Erro ψ, mediana (°)", "{:.1f}"),
    ("psi_frente_trocada", "Frente trocada", "{}"),
    ("tempo_media_ms", "Tempo médio (ms/quadro)", "{:.1f}"),
    ("tempo_p95_ms", "Tempo p95 (ms)", "{:.1f}"),
]


def caminho_gt(video: str) -> str | None:
    """GT do vídeo: o de data/ground_truth; senão o de results/ (fictício)."""
    for caminho in (rotular_gt.caminho_gt(video), f"results/{video}_gt.csv"):
        if os.path.exists(caminho):
            return caminho
    return None


def carregar(video: str):
    """(df, ground_truth ou None, tempos_s ou None) de um vídeo, dos arquivos em results/ e data/."""
    df = io_csv.carregar(caminho_csv(video))
    c_gt = caminho_gt(video)
    gt = rotular_gt.carregar_gt(c_gt) if c_gt else None
    c_t = avaliacao.caminho_tempos(video)
    tempos = avaliacao.carregar_tempos(c_t)["tempo_s"].to_numpy() if os.path.exists(c_t) else None
    return df, gt, tempos


def avaliar(video: str, pasta_figuras: str | None = "results/figuras") -> dict:
    """Resumo de um vídeo (avaliacao.resumo) e, se pasta_figuras, as figuras.

    Imprime os quadros com seleção incorreta ou falso positivo.
    """
    df, gt, tempos = carregar(video)
    if gt is not None:
        c = avaliacao.comparar_com_gt(df, gt)
        for _, s in c[c["situacao"].isin(["incorreta", "falso_positivo"])].iterrows():
            print(f"  {video}, k={s['k']}: {s['situacao'].replace('_', ' ')}"
                  + (f" (centroide a {s['erro_px']:.0f} px do GT)" if s["situacao"] == "incorreta" else ""))
    if pasta_figuras:
        for caminho in graficos.salvar_figuras(df, pasta_figuras, gt):
            if caminho.endswith(".png"):
                print(f"  -> {caminho}")
    return avaliacao.resumo(df, gt, tempos)


def avaliar_todos(videos: list[str], pasta_figuras: str | None = "results/figuras") -> list[dict]:
    """Uma linha por vídeo e, com mais de um, a linha "todos" (avaliacao.resumo_geral)."""
    resumos = [avaliar(v, pasta_figuras) for v in videos]
    if len(videos) > 1:
        resumos.append(avaliacao.resumo_geral([carregar(v) for v in videos]))
    return resumos


def tabela_markdown(resumos: list[dict]) -> str:
    """Tabela em Markdown com COLUNAS_TABELA; "—" onde o dado não existe."""
    def celula(r, chave, fmt):
        v = r.get(chave)
        if v is None or (isinstance(v, float) and v != v):
            return "—"
        texto = fmt.format(v)
        return texto if chave == "video" else texto.replace(".", ",")   # vírgula decimal
    linhas = ["| " + " | ".join(t for _, t, _ in COLUNAS_TABELA) + " |",
              "|" + "---|" * len(COLUNAS_TABELA)]
    linhas += ["| " + " | ".join(celula(r, c, f) for c, _, f in COLUNAS_TABELA) + " |" for r in resumos]
    return "\n".join(linhas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", help="nomes dos vídeos, ex.: video1 video2 (ou ficticio)")
    ap.add_argument("--pasta", default="results/figuras", help="pasta das figuras")
    ap.add_argument("--sem-figuras", action="store_true", help="só a tabela")
    a = ap.parse_args()
    resumos = avaliar_todos(a.videos, None if a.sem_figuras else a.pasta)
    os.makedirs(os.path.dirname(CAMINHO_TABELA), exist_ok=True)
    pd.DataFrame(resumos).to_csv(CAMINHO_TABELA, index=False, float_format="%.6f")
    print()
    print(tabela_markdown(resumos))
    print(f"\ntabela completa -> {CAMINHO_TABELA}")
