"""Confere a H_L sobre um quadro: desenha a grade do piso (mm) projetada na imagem.

Uso:
    python src/conferir_homografia.py data/video1.MP4 [--k 0] [--passo 500]
    python src/conferir_homografia.py --imagem quadro.png      # quadro 3840×2160 já salvo

Projeta pela H_L (Eq. 2, mundo -> imagem) as retas XW = cte e YW = cte a cada
`--passo` mm, os eixos +XW (vermelho) e +YW (verde) a partir da origem, e
grava a figura em results/homografia_<video>_k<k>.jpg, reduzida por ESCALA.
Se a H_L estiver certa, a grade deve ficar regular sobre o piso e a origem
sob a câmera. Rode da raiz do repositório: results/ fica fora do git.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from convencoes import ALTURA_ORIGINAL, ESCALA, LARGURA_ORIGINAL
from pose import imagem_para_mundo

# Espaçamento da grade no piso. 500 mm dá ~460 px entre as retas em
# 3840×2160 (1,08–1,10 mm/px), legível sem poluir o quadro.
PASSO_MM = 500.0
# Comprimento das setas dos eixos +XW e +YW.
EIXO_MM = 500.0


def mundo_para_imagem(XW, YW, H: np.ndarray):
    """Ponto(s) do piso (mm) -> imagem original (px): s[u v 1]ᵀ = H_L[XW YW 1]ᵀ (Eq. 2)."""
    p = H @ np.vstack([np.atleast_1d(XW), np.atleast_1d(YW), np.ones(np.size(XW))])
    return p[0] / p[2], p[1] / p[2]


def limites_do_piso(H: np.ndarray, passo: float):
    """Faixa de XW e YW (mm) que aparece no quadro, arredondada para fora em `passo`."""
    cantos_u = [0, LARGURA_ORIGINAL - 1, LARGURA_ORIGINAL - 1, 0]
    cantos_v = [0, 0, ALTURA_ORIGINAL - 1, ALTURA_ORIGINAL - 1]
    X, Y = imagem_para_mundo(cantos_u, cantos_v, H)
    def fora(a):
        return np.floor(a.min() / passo) * passo, np.ceil(a.max() / passo) * passo
    return fora(X), fora(Y)


def desenhar_grade(quadro: np.ndarray, H: np.ndarray, passo: float = PASSO_MM) -> np.ndarray:
    """Cópia do quadro 3840×2160 com a grade do piso e os eixos do mundo.

    Levanta ValueError se o quadro não for 3840×2160: a H_L só vale nessa
    resolução, em paisagem.
    """
    h, w = quadro.shape[:2]
    if (w, h) != (LARGURA_ORIGINAL, ALTURA_ORIGINAL):
        raise ValueError(f"quadro {w}×{h}: a H_L só vale em {LARGURA_ORIGINAL}×{ALTURA_ORIGINAL}")
    saida = quadro.copy()
    (x0, x1), (y0, y1) = limites_do_piso(H, passo)

    def reta(Xa, Ya, Xb, Yb, cor, esp):
        u, v = mundo_para_imagem([Xa, Xb], [Ya, Yb], H)
        cv2.line(saida, (round(u[0]), round(v[0])), (round(u[1]), round(v[1])), cor, esp, cv2.LINE_AA)

    for X in np.arange(x0, x1 + passo / 2, passo):     # XW = cte
        reta(X, y0, X, y1, (255, 255, 0), 3)
    for Y in np.arange(y0, y1 + passo / 2, passo):     # YW = cte
        reta(x0, Y, x1, Y, (255, 255, 0), 3)

    u, v = mundo_para_imagem([0, EIXO_MM, 0], [0, 0, EIXO_MM], H)
    o = (round(u[0]), round(v[0]))
    cv2.arrowedLine(saida, o, (round(u[1]), round(v[1])), (0, 0, 255), 8, cv2.LINE_AA, tipLength=0.15)
    cv2.arrowedLine(saida, o, (round(u[2]), round(v[2])), (0, 200, 0), 8, cv2.LINE_AA, tipLength=0.15)
    cv2.circle(saida, o, 14, (255, 255, 255), -1, cv2.LINE_AA)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(saida, "+XW", (round(u[1]) + 20, round(v[1])), fonte, 2.5, (0, 0, 255), 6, cv2.LINE_AA)
    cv2.putText(saida, "+YW", (round(u[2]) - 60, round(v[2]) - 30), fonte, 2.5, (0, 200, 0), 6, cv2.LINE_AA)
    cv2.putText(saida, f"grade a cada {passo:g} mm", (40, 100), fonte, 3, (255, 255, 0), 6, cv2.LINE_AA)
    return saida


def ler_quadro(caminho_video: str, k: int) -> np.ndarray:
    """Quadro k do vídeo, lendo em ordem (sem seek), como o main.py: mesmo k do CSV."""
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        raise FileNotFoundError(caminho_video)
    quadro = None
    for _ in range(k + 1):
        ok, quadro = cap.read()
        if not ok:
            cap.release()
            raise ValueError(f"{caminho_video} tem menos de {k + 1} quadros")
    cap.release()
    return quadro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", help="vídeo de data/ (ou use --imagem)")
    ap.add_argument("--imagem", help="quadro 3840×2160 já salvo, no lugar do vídeo")
    ap.add_argument("--k", type=int, default=0, help="índice do quadro no vídeo (o mesmo k do CSV)")
    ap.add_argument("--H", default="data/H.txt")
    ap.add_argument("--passo", type=float, default=PASSO_MM, help="espaçamento da grade (mm)")
    a = ap.parse_args()
    if (a.video is None) == (a.imagem is None):
        ap.error("informe um vídeo ou --imagem")

    if a.imagem:
        quadro = cv2.imread(a.imagem)
        if quadro is None:
            raise FileNotFoundError(a.imagem)
        nome = os.path.splitext(os.path.basename(a.imagem))[0]
    else:
        quadro = ler_quadro(a.video, a.k)
        nome = f"{os.path.splitext(os.path.basename(a.video))[0]}_k{a.k}"

    figura = desenhar_grade(quadro, np.loadtxt(a.H), a.passo)
    figura = cv2.resize(figura, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    os.makedirs("results", exist_ok=True)
    saida = f"results/homografia_{nome}.jpg"
    cv2.imwrite(saida, figura, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"grade a cada {a.passo:g} mm -> {saida}")


if __name__ == "__main__":
    main()
