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


# --- Figuras do relatório ------------------------------------------------------
#
# Uma função por figura; todas recebem o df de io_csv.carregar() e, opcional, o
# ground truth de rotular_gt.carregar_gt(), e devolvem a matplotlib.figure.Figure
# (no notebook ela aparece sozinha; salvar_figuras() grava os arquivos).
# Linhas: só os quadros válidos, ligados dentro de um trecho (lacunas curtas
# não quebram a curva) e interrompidos entre trechos (pose.dividir_trechos).

LARGURA_POL = 3.5          # largura de uma coluna do IEEEconf (pol)
FONTE_PT = 8               # mesma ordem do texto de legenda do IEEEconf
DPI = 300                  # PNG para o Overleaf; o PDF é vetorial
PASSO_SETAS = 30           # uma seta de ψ a cada 30 quadros válidos (~1 s)
COMPRIMENTO_SETA_MM = 150  # ~ meio comprimento do robô na figura
COR_PIPELINE = "#257de0"   # azul (série 1); o GT vai em laranja e com marcador,
COR_GT = "#f47230"         # para não depender só da cor (impressão em P&B)
COR_NEUTRA = "#9c9c9c"     # inválidos, lacunas, grade, cruz do piso
FIGURAS = ("temporais_imagem", "temporais_mundo", "trajetoria", "validade")


def _plt():
    """pyplot só quando uma figura é feita (o resto do módulo não precisa dele)."""
    import matplotlib.pyplot as plt
    return plt


def _estilo() -> dict:
    return {"font.size": FONTE_PT, "axes.titlesize": FONTE_PT, "axes.labelsize": FONTE_PT,
            "legend.fontsize": FONTE_PT - 1, "xtick.labelsize": FONTE_PT - 1,
            "ytick.labelsize": FONTE_PT - 1, "lines.linewidth": 1.0,
            "axes.spines.top": False, "axes.spines.right": False,
            "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
            "savefig.bbox": "tight", "savefig.dpi": DPI}


def tempo(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Eixo do tempo: t_s (s) se preenchido; senão o índice k."""
    t = df["t_s"].to_numpy(dtype=float)
    if np.isfinite(t).all():
        return t, "t (s)"
    return df["k"].to_numpy(dtype=float), "quadro k"


def por_trecho(df: pd.DataFrame, *valores, lacuna_max: int = pose.LACUNA_MAX_QUADROS):
    """Arrays prontos para plt.plot: só os quadros válidos, com um NaN entre trechos.

    `valores`: arrays com um valor por linha do df (ex.: o eixo x e a série).
    Dentro de um trecho os válidos ficam ligados mesmo com inválidos isolados
    entre eles; entre trechos o NaN quebra a linha.
    """
    saida = [[] for _ in valores]
    for i, idx in enumerate(pose.dividir_trechos(df["k"].to_numpy(), df["valido"].to_numpy() == 1, lacuna_max)):
        for lista, v in zip(saida, valores):
            if i:
                lista.append([np.nan])
            lista.append(np.asarray(v, dtype=float)[idx])
    return tuple(np.concatenate(s) if s else np.array([]) for s in saida)


def quebrar_saltos(x, y, limite: float):
    """Põe NaN entre pontos vizinhos com |Δy| > limite (ex.: θI passando de
    +90° para −90°, que é o mesmo eixo), para a linha não cruzar o gráfico."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    salto = np.flatnonzero(np.abs(np.diff(y)) > limite) + 1
    return np.insert(x, salto, np.nan), np.insert(y, salto, np.nan)


def _gt_visivel(df: pd.DataFrame, gt: pd.DataFrame | None) -> pd.DataFrame | None:
    """Linhas visíveis do GT cujo k está no df, com o t_s/k do df para o eixo x."""
    if gt is None:
        return None
    t, _ = tempo(df)
    eixo = pd.DataFrame({"k": df["k"].to_numpy(), "_t": t})
    g = gt[gt["visivel"] == 1].merge(eixo, on="k")
    return g if len(g) else None


def _temporais(df, gt, series, titulo):
    plt = _plt()
    t, rotulo_t = tempo(df)
    g = _gt_visivel(df, gt)
    with plt.rc_context(_estilo()):
        fig, eixos = plt.subplots(len(series), 1, sharex=True,
                                  figsize=(LARGURA_POL, 1.25 * len(series) + 0.4))
        for ax, (rotulo, y, y_gt, salto) in zip(eixos, series):
            xs, ys = por_trecho(df, t, y)
            if salto is not None:
                xs, ys = quebrar_saltos(xs, ys, salto)
            ax.plot(xs, ys, color=COR_PIPELINE, label="pipeline")
            if g is not None:
                ax.plot(g["_t"], y_gt(g), linestyle="none", marker="o", markersize=3.5,
                        markerfacecolor="none", markeredgecolor=COR_GT, markeredgewidth=0.9,
                        label="ground truth")
            ax.set_ylabel(rotulo)
        eixos[-1].set_xlabel(rotulo_t)
        eixos[0].set_title(titulo, loc="left")
        if g is not None:   # abaixo do eixo do tempo: não cobre a curva nem o título
            eixos[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
        fig.align_ylabels(eixos)
    return fig


def temporais_imagem(df: pd.DataFrame, gt: pd.DataFrame | None = None):
    """uc, vc (px, 3840×2160) e θI (graus) ao longo do tempo."""
    return _temporais(df, gt, [
        ("$u_c$ (px)", df["uc_px"], lambda g: g["uc_px"], None),
        ("$v_c$ (px)", df["vc_px"], lambda g: g["vc_px"], None),
        # θI é um eixo em (−90°, 90°]: a passagem por ±90° não é um giro de 180°
        (r"$\theta_I$ (°)", np.degrees(df["thetaI_rad"]), lambda g: np.degrees(g["thetaI_rad"]), 90.0),
    ], f"{df['video'].iloc[0]}: pose na imagem")


def _psi_gt_continuo(df: pd.DataFrame, g: pd.DataFrame) -> np.ndarray:
    """ψ do GT (graus) somado do múltiplo de 360° que o põe na curva desenrolada."""
    psi = psi_continuo_graus(df)
    ok = np.isfinite(psi)
    if not ok.any():
        return np.degrees(g["psi_rad"].to_numpy())
    ref = np.interp(g["k"].to_numpy(dtype=float), df["k"].to_numpy(dtype=float)[ok], psi[ok])
    bruto = np.degrees(g["psi_rad"].to_numpy())
    return bruto + 360 * np.round((ref - bruto) / 360)


def temporais_mundo(df: pd.DataFrame, gt: pd.DataFrame | None = None):
    """XW, YW (mm) e ψ desenrolado (graus) ao longo do tempo."""
    return _temporais(df, gt, [
        ("$X_W$ (mm)", df["XW_mm"], lambda g: g["XW_mm"], None),
        ("$Y_W$ (mm)", df["YW_mm"], lambda g: g["YW_mm"], None),
        (r"$\psi$ (°)", psi_continuo_graus(df), lambda g: _psi_gt_continuo(df, g), None),
    ], f"{df['video'].iloc[0]}: pose no mundo")


def trajetoria(df: pd.DataFrame, gt: pd.DataFrame | None = None, passo_setas: int = PASSO_SETAS):
    """Trajetória vista de cima, orientada como na imagem.

    Eixo horizontal = YW, com +YW para a esquerda; vertical = XW, com +XW para
    cima (CONVENCOES.md). Assim a figura bate com o vídeo. Setas = ψ a cada
    `passo_setas` quadros válidos; círculo = início, quadrado = fim; + = origem
    (cruz do piso). Com gt, os centroides clicados aparecem como anéis.
    """
    plt = _plt()
    validos = df[df["valido"] == 1]
    with plt.rc_context(_estilo()):
        fig, ax = plt.subplots(figsize=(LARGURA_POL, LARGURA_POL * 0.75))
        ax.plot(*por_trecho(df, df["YW_mm"], df["XW_mm"]), color=COR_PIPELINE, label="pipeline")
        if len(validos):
            s = validos.iloc[::passo_setas]
            ax.quiver(s["YW_mm"], s["XW_mm"], COMPRIMENTO_SETA_MM * np.sin(s["psi_rad"]),
                      COMPRIMENTO_SETA_MM * np.cos(s["psi_rad"]), angles="xy", scale_units="xy",
                      scale=1, color=COR_PIPELINE, width=0.006, headwidth=4, headlength=4.5,
                      zorder=3)
            ini, fim = validos.iloc[0], validos.iloc[-1]
            ax.plot(ini["YW_mm"], ini["XW_mm"], "o", color="black", markersize=5, zorder=4)
            ax.plot(fim["YW_mm"], fim["XW_mm"], "s", color="black", markersize=5, zorder=4)
            ax.annotate("início", (ini["YW_mm"], ini["XW_mm"]), xytext=(4, 4), textcoords="offset points")
            ax.annotate("fim", (fim["YW_mm"], fim["XW_mm"]), xytext=(4, -9), textcoords="offset points")
        g = _gt_visivel(df, gt)
        if g is not None:
            ax.plot(g["YW_mm"], g["XW_mm"], linestyle="none", marker="o", markersize=3.5,
                    markerfacecolor="none", markeredgecolor=COR_GT, markeredgewidth=0.9,
                    label="ground truth")
            ax.legend(loc="best", frameon=False)
        ax.plot(0, 0, "+", color=COR_NEUTRA, markersize=8, markeredgewidth=1.2, zorder=1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.invert_xaxis()                     # +YW para a esquerda, como na imagem
        ax.set_xlabel(r"$Y_W$ (mm) $\leftarrow$")
        ax.set_ylabel(r"$X_W$ (mm) $\rightarrow$")
        ax.set_title(f"{df['video'].iloc[0]}: trajetória (vista de cima)", loc="left")
    return fig


def validade(df: pd.DataFrame, lacuna_max: int = pose.LACUNA_MAX_QUADROS):
    """Quadros válidos (faixa azul) e inválidos ao longo do tempo.

    Lacunas que separam trechos (mais de `lacuna_max` inválidos) ficam
    sombreadas e com o número de quadros. O título traz a taxa de válidos.
    """
    plt = _plt()
    t, rotulo_t = tempo(df)
    valido = df["valido"].to_numpy() == 1
    with plt.rc_context(_estilo()):
        fig, ax = plt.subplots(figsize=(LARGURA_POL, 1.1))
        meio = np.median(np.diff(t)) / 2 if len(t) > 1 else 0.5
        ax.fill_between(t, 0, valido.astype(float), step="mid", color=COR_PIPELINE, linewidth=0)
        k = df["k"].to_numpy()
        inicio = None
        for i in range(len(k) + 1):
            if i < len(k) and not valido[i]:
                inicio = i if inicio is None else inicio
                continue
            if inicio is not None and i - inicio > lacuna_max:
                ax.axvspan(t[inicio] - meio, t[i - 1] + meio, color=COR_NEUTRA, alpha=0.25, linewidth=0)
                ax.text((t[inicio] + t[i - 1]) / 2, 1.08, f"{i - inicio} q.", ha="center",
                        va="bottom", fontsize=FONTE_PT - 1)
            inicio = None
        ax.set_ylim(0, 1.35)
        ax.set_yticks([0, 1], ["inválido", "válido"])
        ax.grid(False)
        if len(t):
            ax.set_xlim(t[0] - meio, t[-1] + meio)
        ax.set_xlabel(rotulo_t)
        ax.set_title(f"{df['video'].iloc[0]}: {valido.mean():.1%} dos quadros válidos".replace(".", ","), loc="left")
    return fig


def salvar_figuras(df: pd.DataFrame, pasta: str = "results/figuras", gt: pd.DataFrame | None = None,
                   formatos=("png", "pdf"), passo_setas: int = PASSO_SETAS) -> list[str]:
    """Grava as quatro figuras como <pasta>/<video>_<figura>.<formato>.

    Devolve os caminhos gravados. O PDF é o que vai para o Overleaf (vetorial);
    o PNG é para olhar rápido.
    """
    import os
    plt = _plt()
    os.makedirs(pasta, exist_ok=True)
    video = str(df["video"].iloc[0])
    figs = {"temporais_imagem": temporais_imagem(df, gt), "temporais_mundo": temporais_mundo(df, gt),
            "trajetoria": trajetoria(df, gt, passo_setas), "validade": validade(df)}
    caminhos = []
    for nome, fig in figs.items():
        for ext in formatos:
            caminho = os.path.join(pasta, f"{video}_{nome}.{ext}")
            with plt.rc_context(_estilo()):
                fig.savefig(caminho)
            caminhos.append(caminho)
        plt.close(fig)
    return caminhos
