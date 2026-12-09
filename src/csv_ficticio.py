"""Dados fictícios no formato do projeto, para testar métricas e gráficos sem o
pipeline: CSV de pose, tempos por quadro e ground truth.

A trajetória é um "8" no piso, percorrido sempre para a frente, como o robô
dos vídeos (~0,35 m/s). A imagem sai dela pela H_L real (data/H.txt), então
os números têm a ordem de grandeza dos vídeos. Os defeitos são postos de
propósito, para as métricas terem o que achar:
    - quadros inválidos soltos (TAXA_INVALIDOS) e uma lacuna longa (LACUNA),
      que separa dois trechos;
    - seleções da cruz do piso no lugar do marcador (QUADROS_CRUZ), duas delas
      em quadros da amostra do ground truth e uma fora dela;
    - um quadro com o marcador cortado no ground truth em que o pipeline
      aceitou um componente (QUADRO_CORTADO: falso positivo);
    - ruído do centroide e viés do θI da ordem dos medidos nos vídeos
      (docs/ground_truth.md).

Uso:
    python src/csv_ficticio.py            # results/ficticio_pose.csv, ficticio_tempos.csv e ficticio_gt.csv
    python src/metricas_graficos.py ficticio
"""

from __future__ import annotations

import os

import numpy as np

import avaliacao
import io_csv
import pose
import rotular_gt
from convencoes import caminho_csv, wrap_pi

VIDEO = "ficticio"
CAMINHO_H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "H.txt")
CAMINHO_GT = f"results/{VIDEO}_gt.csv"   # fora de data/ground_truth, que é só dos vídeos

FPS = 30000 / 1001
PERIODO_S = 24.0              # uma volta no "8" (~8,5 m) a ~0,35 m/s
AMPLITUDE_YW_MM = 1400.0      # horizontal na imagem: u de ~680 a ~3230 px
AMPLITUDE_XW_MM = 700.0       # vertical: v de ~430 a ~1730 px
FASE_RAD = 2.0                # começa longe da cruz do piso, para não confundir com ela
MEIO_MARCADOR_MM = 70.0       # meio eixo maior (~65 px na imagem)

TAXA_INVALIDOS = 0.03         # inválidos soltos
LACUNA = (400, 430)           # 31 quadros inválidos > pose.LACUNA_MAX_QUADROS: dois trechos
QUADROS_CRUZ = (195, 250, 615)  # 195 e 615 são da amostra (15 + 30n); 250 não
QUADRO_CORTADO = 15           # GT: marcador cortado (visivel = 0); pipeline: válido

RUIDO_CENTROIDE_PX = 1.5      # pipeline × GT: 1,7 px em mediana nos vídeos
VIES_THETA_GRAUS = -1.2       # viés do θI do pipeline contra o GT nos vídeos
RUIDO_THETA_GRAUS = 1.6
RUIDO_CLIQUE_PX = 1.0         # erro de cada clique do ground truth

TEMPO_MEDIO_S = 0.030         # tempo de processamento por quadro
DISPERSAO_TEMPO = 0.15        # desvio do log do tempo (lognormal)
FATOR_PRIMEIRO_QUADRO = 4.0   # o 1º quadro paga a inicialização


def _imagem(H, X, Y):
    """Mundo (mm) -> imagem original (px) pela H_L (Eq. 2)."""
    p = H @ np.vstack([X, Y, np.ones_like(X)])
    return p[0] / p[2], p[1] / p[2]


def _eixo(du, dv):
    """Direção de um vetor na imagem como eixo, em (−π/2, π/2]."""
    return wrap_pi(2 * np.arctan2(dv, du)) / 2


def _mais_perto(psi, ref):
    """Entre psi e psi + π, o mais perto de ref (o que a continuidade faria)."""
    return np.where(np.abs(wrap_pi(psi - ref)) <= np.pi / 2, wrap_pi(psi), wrap_pi(psi + np.pi))


def simular(n: int = 900, seed: int = 0, H: np.ndarray | None = None) -> dict:
    """Gera os dados sem gravar nada.

    Saída: {"pose": linhas do CSV de pose (list[dict]), "tempos_s": array,
    "gt": linhas do ground truth (list[dict]), "verdade": dict com k, XW, YW,
    psi verdadeiros}.
    """
    rng = np.random.default_rng(seed)
    H = np.loadtxt(CAMINHO_H) if H is None else H
    k = np.arange(n)
    w = 2 * np.pi * k / FPS / PERIODO_S + FASE_RAD
    X = AMPLITUDE_XW_MM * np.sin(2 * w)
    Y = AMPLITUDE_YW_MM * np.sin(w)
    psi = wrap_pi(np.arctan2(np.gradient(Y), np.gradient(X)))   # anda sempre para a frente

    # pontas do marcador na imagem: centroide e eixo verdadeiros
    uf, vf = _imagem(H, X + MEIO_MARCADOR_MM * np.cos(psi), Y + MEIO_MARCADOR_MM * np.sin(psi))
    ut, vt = _imagem(H, X - MEIO_MARCADOR_MM * np.cos(psi), Y - MEIO_MARCADOR_MM * np.sin(psi))
    uc, vc = (uf + ut) / 2, (vf + vt) / 2
    theta = _eixo(uf - ut, vf - vt)

    # o que o pipeline mediria
    uc_p = uc + rng.normal(0, RUIDO_CENTROIDE_PX, n)
    vc_p = vc + rng.normal(0, RUIDO_CENTROIDE_PX, n)
    erro_th = np.radians(VIES_THETA_GRAUS + rng.normal(0, RUIDO_THETA_GRAUS, n))
    th_p = _eixo(np.cos(theta + erro_th), np.sin(theta + erro_th))

    valido = rng.random(n) > TAXA_INVALIDOS
    valido[LACUNA[0]:LACUNA[1] + 1] = False
    cruz_u, cruz_v = _imagem(H, np.array([0.0]), np.array([0.0]))
    for kc in (*QUADROS_CRUZ, QUADRO_CORTADO):
        if kc < n:
            valido[kc] = True
    for kc in QUADROS_CRUZ:
        if kc < n:   # o pipeline pegou a cruz: centroide nela, eixo num dos braços
            uc_p[kc] = cruz_u[0] + rng.normal(0, RUIDO_CENTROIDE_PX)
            vc_p[kc] = cruz_v[0] + rng.normal(0, RUIDO_CENTROIDE_PX)
            th_p[kc] = 0.0

    linhas, psi_ant = [], None
    for i in range(n):
        linha = io_csv.nova_linha(VIDEO, i, FPS)
        if valido[i]:
            Xp, Yp, psi_amb = pose.pose_mundo(uc_p[i], vc_p[i], th_p[i], H)
            ref = psi[i] if psi_ant is None or i not in QUADROS_CRUZ else psi_ant
            psi_p = float(_mais_perto(psi_amb, ref))
            psi_ant = psi_p
            linha.update(valido=1, uc_px=float(uc_p[i]), vc_px=float(vc_p[i]), thetaI_rad=float(th_p[i]),
                         XW_mm=float(Xp), YW_mm=float(Yp), psi_rad=psi_p)
        linhas.append(linha)

    tempos = TEMPO_MEDIO_S * np.exp(rng.normal(-DISPERSAO_TEMPO ** 2 / 2, DISPERSAO_TEMPO, n))
    if n:
        tempos[0] *= FATOR_PRIMEIRO_QUADRO

    gt = []
    for kg, origem in rotular_gt.amostra_k(VIDEO, n):
        rotulo = None
        if kg != QUADRO_CORTADO and not LACUNA[0] <= kg <= LACUNA[1]:
            frente = (uf[kg] + rng.normal(0, RUIDO_CLIQUE_PX), vf[kg] + rng.normal(0, RUIDO_CLIQUE_PX))
            tras = (ut[kg] + rng.normal(0, RUIDO_CLIQUE_PX), vt[kg] + rng.normal(0, RUIDO_CLIQUE_PX))
            rotulo = rotular_gt.rotulo_de_pontos(frente, tras, H)
        gt.append(rotular_gt.linha_gt(VIDEO, n, kg, origem, rotulo))

    return {"pose": linhas, "tempos_s": tempos, "gt": gt,
            "verdade": {"k": k, "XW_mm": X, "YW_mm": Y, "psi_rad": psi}}


def gerar(n: int = 900, seed: int = 0):
    """Grava o CSV de pose, os tempos e o ground truth fictícios; devolve o df de pose."""
    dados = simular(n, seed)
    df = io_csv.salvar(dados["pose"], caminho_csv(VIDEO))
    avaliacao.salvar_tempos(dados["tempos_s"], avaliacao.caminho_tempos(VIDEO))
    if dados["gt"]:
        rotular_gt.salvar_gt(dados["gt"], CAMINHO_GT)
    return df


if __name__ == "__main__":
    df = gerar()
    print(f"{len(df)} quadros -> {caminho_csv(VIDEO)}, {avaliacao.caminho_tempos(VIDEO)} e {CAMINHO_GT}")
