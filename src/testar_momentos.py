"""Testa a etapa 4 sem depender da segmentação: máscara feita à mão ou sintética.

Uso:
    python src/testar_momentos.py                       # retângulo sintético a 30°
    python src/testar_momentos.py --angulo -60
    python src/testar_momentos.py --mascara minha_mascara.png [--quadro quadro.png]

A máscara feita à mão é qualquer imagem em que o marcador seja claro (> 127)
sobre fundo escuro, no tamanho do quadro reduzido (960×540 com ESCALA = 0,25).
Imprime os momentos e grava a sobreposição em results/momentos_teste.png.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

import pose
from convencoes import ALTURA_ORIGINAL, ESCALA, LARGURA_ORIGINAL
from overlay import desenhar_overlay


def mascara_sintetica(angulo_graus: float, centro=(600.0, 220.0), tamanho=(120, 50)) -> np.ndarray:
    """Retângulo no quadro reduzido, com ângulo a partir de +u (horário na tela)."""
    h, w = round(ALTURA_ORIGINAL * ESCALA), round(LARGURA_ORIGINAL * ESCALA)
    m = np.zeros((h, w), np.uint8)
    caixa = cv2.boxPoints((centro, tamanho, angulo_graus))
    cv2.fillPoly(m, [np.round(caixa).astype(np.int32)], 255)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mascara", help="PNG da máscara (marcador claro, fundo escuro)")
    ap.add_argument("--quadro", help="imagem de fundo para a sobreposição (opcional)")
    ap.add_argument("--angulo", type=float, default=30.0, help="ângulo do retângulo sintético (graus)")
    ap.add_argument("--saida", default="results/momentos_teste.png")
    a = ap.parse_args()

    if a.mascara:
        cinza = cv2.imread(a.mascara, cv2.IMREAD_GRAYSCALE)
        if cinza is None:
            raise FileNotFoundError(a.mascara)
        mascara = np.where(cinza > 127, 255, 0).astype(np.uint8)
    else:
        mascara = mascara_sintetica(a.angulo)

    if a.quadro:
        fundo = cv2.imread(a.quadro)
        if fundo is None:
            raise FileNotFoundError(a.quadro)
    else:
        fundo = cv2.cvtColor(mascara // 3, cv2.COLOR_GRAY2BGR)

    escala = mascara.shape[1] / LARGURA_ORIGINAL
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
