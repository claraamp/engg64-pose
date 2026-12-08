"""Etapa 6 — métricas: taxa de válidos, seleções incorretas, tempo por quadro.

Responsável: Amanda. Lê os CSVs com io_csv.carregar().
"""

from __future__ import annotations

import pandas as pd


def taxa_validos(df: pd.DataFrame) -> float:
    return float(df["valido"].mean())


def selecoes_incorretas(df: pd.DataFrame, ground_truth: pd.DataFrame, tol_px: float = 20.0) -> int:
    """Conta quadros válidos cujo centroide está a mais de `tol_px` do GT.

    ground_truth: rotular_gt.carregar_gt(), com uc_px/vc_px em 3840×2160 nos k
    rotulados; comparar só os k em comum e com visivel = 1.
    """
    raise NotImplementedError  # TODO(Amanda)
