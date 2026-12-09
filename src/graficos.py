"""Etapa 6 — figuras do relatório.

Responsável: Amanda. Ângulos ficam em rad no CSV e viram graus só aqui;
ψ é desenrolado com np.unwrap antes de plotar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import pose


def psi_continuo_graus(df: pd.DataFrame, lacuna_max: int = pose.LACUNA_MAX_QUADROS) -> np.ndarray:
    """ψ desenrolado, em graus, um valor por linha do df (NaN nos inválidos).

    Desenrola por trecho (pose.dividir_trechos): dentro de um trecho, np.unwrap
    tira os saltos de 360° da passagem por ±180°. Na lacuna entre trechos fica
    NaN, para o gráfico não ligar os pontos através dela. Cada trecho é
    deslocado de um múltiplo de 360° para começar o mais perto possível do fim
    do anterior, então a curva não pula 360° só por causa da lacuna.
    """
    psi = df["psi_rad"].to_numpy(dtype=float)
    saida = np.full(len(df), np.nan)
    fim_anterior = None
    for idx in pose.dividir_trechos(df["k"].to_numpy(), df["valido"].to_numpy() == 1, lacuna_max):
        trecho = np.unwrap(psi[idx])
        if fim_anterior is not None:
            trecho = trecho + 2 * np.pi * np.round((fim_anterior - trecho[0]) / (2 * np.pi))
        saida[idx] = trecho
        fim_anterior = trecho[-1]
    return np.degrees(saida)


# TODO(Amanda): temporais de uc, vc, θI; temporais de XW, YW, ψ;
# trajetória XW × YW com início, fim e setas; validade por quadro.
