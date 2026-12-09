"""Continuidade de ψ nos CSVs do pipeline: saltos e erro contra o ground truth.

Uso (depois de rodar o main.py nos vídeos):
    python src/avaliar_psi.py video1 video2

Lê results/<video>_pose.csv e data/ground_truth/<video>_gt.csv e imprime, por
vídeo: nº de trechos, saltos |Δψ| > 90° entre quadros válidos vizinhos
(esperado: 0) e o erro de ψ contra o ground truth (mediana, máximo e quadros
com a frente trocada, esperado: 0).
"""

from __future__ import annotations

import argparse
import os

import avaliacao
import io_csv
import pose
import rotular_gt
from convencoes import caminho_csv


def resumo(video: str) -> dict:
    df = io_csv.carregar(caminho_csv(video))
    trechos = pose.dividir_trechos(df["k"].to_numpy(), df["valido"].to_numpy() == 1)
    saltos = avaliacao.saltos_psi(df)
    r = {"video": video, "quadros": len(df), "validos": int(df["valido"].sum()),
         "trechos": len(trechos), "saltos_90": len(saltos)}
    gt_csv = rotular_gt.caminho_gt(video)
    if os.path.exists(gt_csv):
        r.update(avaliacao.erro_psi(df, rotular_gt.carregar_gt(gt_csv)))
    for _, s in saltos.iterrows():
        print(f"  {video}: salto de {s['dpsi_graus']:+.1f}° entre k={s['k_antes']} e k={s['k']}")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", help="nomes dos vídeos, ex.: video1 video2")
    for v in ap.parse_args().videos:
        r = resumo(v)
        linha = (f"{r['video']}: {r['validos']}/{r['quadros']} válidos em {r['trechos']} trecho(s); "
                 f"saltos > 90°: {r['saltos_90']}")
        if "n" in r:
            linha += (f"; vs GT ({r['n']} quadros): mediana {r['mediana_graus']:.2f}°, "
                      f"máx {r['max_graus']:.2f}°, frente trocada em {r['n_frente_trocada']}")
        print(linha)
