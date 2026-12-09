"""Etapa 6 — métricas: taxa de válidos, seleções incorretas, tempo por quadro.

Responsável: Amanda. Lê os CSVs com io_csv.carregar().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import pose
from convencoes import wrap_pi


def taxa_validos(df: pd.DataFrame) -> float:
    return float(df["valido"].mean())


def selecoes_incorretas(df: pd.DataFrame, ground_truth: pd.DataFrame, tol_px: float = 20.0) -> int:
    """Conta quadros válidos cujo centroide está a mais de `tol_px` do GT.

    ground_truth: rotular_gt.carregar_gt(), com uc_px/vc_px em 3840×2160 nos k
    rotulados; comparar só os k em comum e com visivel = 1.
    """
    raise NotImplementedError  # TODO(Amanda)


# --- Continuidade de ψ (card "Resolver ambiguidade de 180° em ψ") -------------

LIMIAR_SALTO_GRAUS = 90.0   # salto maior que isso entre vizinhos = frente trocada


def saltos_psi(df: pd.DataFrame, limiar_graus: float = LIMIAR_SALTO_GRAUS,
               lacuna_max: int = pose.LACUNA_MAX_QUADROS) -> pd.DataFrame:
    """Saltos de ψ entre quadros válidos vizinhos do mesmo trecho.

    |Δψ| é a menor diferença angular (wrap em (−π, π]). Um salto acima de
    `limiar_graus` (padrão 90°) entre vizinhos indica a frente trocada no meio
    de um trecho: a 30 fps o robô não gira 90° entre dois quadros. O esperado é
    nenhum. Entre trechos (lacuna longa) não compara, porque lá o robô pode
    ter girado de verdade.
    Saída: DataFrame com k_antes, k, dpsi_graus, um por salto (vazio se não há).
    """
    k = df["k"].to_numpy()
    psi = df["psi_rad"].to_numpy(dtype=float)
    linhas = []
    for idx in pose.dividir_trechos(k, df["valido"].to_numpy() == 1, lacuna_max):
        d = np.degrees(wrap_pi(np.diff(psi[idx])))
        for j in np.flatnonzero(np.abs(d) > limiar_graus):
            linhas.append({"k_antes": int(k[idx[j]]), "k": int(k[idx[j + 1]]), "dpsi_graus": float(d[j])})
    return pd.DataFrame(linhas, columns=["k_antes", "k", "dpsi_graus"])


def erro_psi(df: pd.DataFrame, ground_truth: pd.DataFrame) -> dict:
    """Erro de ψ contra o ground truth, nos k válidos no pipeline e visíveis no GT.

    ground_truth: rotular_gt.carregar_gt(), em que o ψ sai dos cliques de frente
    e trás (sem ambiguidade). Erro = |ψ − ψ_GT| em graus, em [0°, 180°].
    Saída: n (quadros comparados), mediana_graus, max_graus e
    n_frente_trocada (erro > 90°: a frente ficou do lado errado).
    """
    gt = ground_truth[ground_truth["visivel"] == 1][["k", "psi_rad"]]
    m = df[df["valido"] == 1][["k", "psi_rad"]].merge(gt, on="k", suffixes=("", "_gt"))
    erro = np.degrees(np.abs(wrap_pi(m["psi_rad"].to_numpy() - m["psi_rad_gt"].to_numpy())))
    if len(erro) == 0:
        return {"n": 0, "mediana_graus": np.nan, "max_graus": np.nan, "n_frente_trocada": 0}
    return {"n": int(len(erro)), "mediana_graus": float(np.median(erro)),
            "max_graus": float(np.max(erro)), "n_frente_trocada": int(np.sum(erro > 90.0))}
