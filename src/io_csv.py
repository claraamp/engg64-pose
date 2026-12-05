"""Leitura e escrita do CSV de resultados, sempre no formato de convencoes.py."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from convencoes import (
    COLUNAS_CSV,
    COLUNAS_POSE,
    CSV_DECIMAIS,
    CSV_ENCODING,
    CSV_SEPARADOR,
)


def fps_medido(n_quadros: int, t_ultimo_ms: float, fps_reserva: float) -> float:
    """Taxa de quadros pelos timestamps: (n_quadros − 1) / tempo do último quadro.

    Entrada: nº de quadros lidos, CAP_PROP_POS_MSEC do último (ms) e o fps a
    usar quando não há intervalo para medir (1 quadro só). Saída: quadros/s.
    Não usar CAP_PROP_FPS no lugar: no video1 ele dá 29,992 em vez de
    30000/1001 (ver inspecionar_videos.py), e o t_s do último quadro sairia
    17 ms menor que o timestamp real.
    """
    if n_quadros > 1 and t_ultimo_ms > 0:
        return (n_quadros - 1) / (t_ultimo_ms / 1000)
    return fps_reserva


def nova_linha(video: str, k: int, fps: float) -> dict:
    """Linha de um quadro ainda sem detecção (inválida por padrão).

    `fps` deve ser o medido (fps_medido), não o CAP_PROP_FPS.
    """
    linha = {c: np.nan for c in COLUNAS_CSV}
    linha.update(video=video, k=int(k), t_s=k / fps, valido=0)
    return linha


def validar(df: pd.DataFrame) -> None:
    """Falha cedo se o DataFrame não respeitar o contrato."""
    if list(df.columns) != COLUNAS_CSV:
        raise ValueError(f"Colunas erradas: {list(df.columns)}; esperado {COLUNAS_CSV}")
    if not df["valido"].isin([0, 1]).all():
        raise ValueError("'valido' deve ser 0 ou 1")
    invalidos = df["valido"] == 0
    if df.loc[invalidos, COLUNAS_POSE].notna().any().any():
        raise ValueError("Quadros inválidos devem ter as colunas de pose vazias (NaN)")
    validos = ~invalidos
    if df.loc[validos, COLUNAS_POSE].isna().any().any():
        raise ValueError("Quadros válidos precisam de todas as colunas de pose")
    th = df.loc[validos, "thetaI_rad"]
    if ((th <= -np.pi / 2 - 1e-9) | (th > np.pi / 2 + 1e-9)).any():
        raise ValueError("thetaI_rad fora de (−π/2, π/2]")
    psi = df.loc[validos, "psi_rad"]
    if ((psi <= -np.pi - 1e-9) | (psi > np.pi + 1e-9)).any():
        raise ValueError("psi_rad fora de (−π, π]")


def salvar(linhas: list[dict] | pd.DataFrame, caminho: str) -> pd.DataFrame:
    df = linhas if isinstance(linhas, pd.DataFrame) else pd.DataFrame(linhas)
    df = df[COLUNAS_CSV].astype({"k": int, "valido": int})
    validar(df)
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    df.to_csv(caminho, sep=CSV_SEPARADOR, index=False,
              float_format=CSV_DECIMAIS, encoding=CSV_ENCODING)
    return df


def carregar(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho, sep=CSV_SEPARADOR, encoding=CSV_ENCODING)
    validar(df)
    return df
