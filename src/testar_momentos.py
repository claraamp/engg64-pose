"""Testa a etapa 4 sem depender da segmentação: máscara feita à mão ou sintética.

Uso:
    python src/testar_momentos.py                       # retângulo sintético a 30°
    python src/testar_momentos.py --angulo -60
    python src/testar_momentos.py --mascara minha_mascara.png [--quadro quadro.png]

A máscara feita à mão é qualquer imagem 16:9 em que o marcador seja claro
(> 127) sobre fundo escuro. A escala sai da largura da máscara (largura/3840):
pode ser do tamanho do quadro reduzido (1920×1080 com ESCALA = 0,5) ou de
qualquer outro tamanho 16:9.
Imprime os momentos e grava a sobreposição em results/momentos_teste.png.
Rode da raiz do repositório, para a figura ir para results/ (fora do git).
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import pose
from convencoes import ALTURA_ORIGINAL, ESCALA, LARGURA_ORIGINAL, para_reduzida
from overlay import desenhar_overlay


# Retângulo sintético dado em px do quadro ORIGINAL 3840×2160, para ser o
# mesmo marcador com qualquer ESCALA: 480×200 px em (2402, 882), que vira
# 240×100 px a 0,5 e 120×50 px a 0,25.
CENTRO_SINTETICO = (2402.0, 882.0)
TAMANHO_SINTETICO = (480.0, 200.0)


def mascara_sintetica(angulo_graus: float, escala: float = ESCALA,
                      centro=CENTRO_SINTETICO, tamanho=TAMANHO_SINTETICO) -> np.ndarray:
    """Retângulo no quadro reduzido por `escala`, com ângulo a partir de +u
    (horário na tela). `centro` e `tamanho` em px do quadro original."""
    h, w = round(ALTURA_ORIGINAL * escala), round(LARGURA_ORIGINAL * escala)
    m = np.zeros((h, w), np.uint8)
    c_s = tuple(float(x) for x in para_reduzida(*centro, escala))
    t_s = (tamanho[0] * escala, tamanho[1] * escala)
    caixa = cv2.boxPoints((c_s, t_s, angulo_graus))
    cv2.fillPoly(m, [np.round(caixa).astype(np.int32)], 255)
    return m


def escala_da_mascara(mascara: np.ndarray) -> float:
    """Escala da máscara em relação a 3840×2160, tirada da largura.

    Levanta ValueError se a máscara não for 16:9 (com folga de 1 px de
    arredondamento): com outra proporção, o vc sairia errado sem aviso.
    """
    h, w = mascara.shape[:2]
    escala = w / LARGURA_ORIGINAL
    if abs(h - ALTURA_ORIGINAL * escala) > 1:
        raise ValueError(f"máscara {w}×{h} não é 16:9: esperado {w}×"
                         f"{ALTURA_ORIGINAL * escala:g} para a largura {w}")
    return escala


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mascara", help="PNG da máscara (marcador claro, fundo escuro)")
    ap.add_argument("--quadro", help="imagem de fundo para a sobreposição (opcional)")
    ap.add_argument("--angulo", type=float, default=30.0, help="ângulo do retângulo sintético (graus)")
    ap.add_argument("--escala", type=float, default=ESCALA,
                    help=f"escala do retângulo sintético (padrão: ESCALA = {ESCALA:g})")
    ap.add_argument("--saida", default="results/momentos_teste.png")
    a = ap.parse_args()

    if a.mascara:
        cinza = cv2.imread(a.mascara, cv2.IMREAD_GRAYSCALE)
        if cinza is None:
            raise FileNotFoundError(a.mascara)
        mascara = np.where(cinza > 127, 255, 0).astype(np.uint8)
    else:
        mascara = mascara_sintetica(a.angulo, a.escala)

    if a.quadro:
        fundo = cv2.imread(a.quadro)
        if fundo is None:
            raise FileNotFoundError(a.quadro)
    else:
        fundo = cv2.cvtColor(mascara // 3, cv2.COLOR_GRAY2BGR)

    escala = escala_da_mascara(mascara)
    e = pose.elipse_equivalente(mascara)
    uc, vc, th = pose.pose_imagem(mascara, escala)

    print(f"máscara {mascara.shape[1]}×{mascara.shape[0]} (escala {escala:g})")
    print(f"m00 = {e.m00:.0f} px | centroide reduzido = ({e.u:.2f}, {e.v:.2f})")
    print(f"centroide original (uc, vc) = ({uc:.2f}, {vc:.2f}) px")
    print(f"mu20 = {e.mu20:.4e} | mu02 = {e.mu02:.4e} | mu11 = {e.mu11:.4e}")
    print(f"a = {e.a:.2f} px | b = {e.b:.2f} px | rho = {e.rho:.2f}")
    print(f"thetaI = {th:.6f} rad = {np.degrees(th):.2f}°"
          + ("" if e.orientacao_confiavel else "  (pouco confiável: rho baixo)"))
    if not a.mascara:
        print(f"esperado: {a.angulo:.2f}° (levado para (−90°, 90°])")

    img = desenhar_overlay(fundo, mascara, e, pose=(uc, vc, th))
    os.makedirs(os.path.dirname(a.saida) or ".", exist_ok=True)
    cv2.imwrite(a.saida, img)
    print(f"sobreposição -> {a.saida}")


if __name__ == "__main__":
    main()
