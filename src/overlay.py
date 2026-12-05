"""Sobreposição da etapa 4: contorno, elipse equivalente, eixos e centroide.

Responsável: Clara.

Serve para conferir a etapa 4 quadro a quadro e para os dois vídeos com
sobreposição da entrega. Desenha com OpenCV (BGR), sem matplotlib, para poder
ir direto para um cv2.VideoWriter.

O quadro pode ter o tamanho da máscara (quadro reduzido) ou outro tamanho
(ex.: o original 3840×2160): as coordenadas são levadas para o quadro com a
mesma convenção de centro de pixel de convencoes.para_original().
"""

from __future__ import annotations

import cv2
import numpy as np

from pose import ElipseEquivalente, elipse_equivalente

# Cores em BGR (as mesmas do ED9: contorno amarelo, elipse magenta,
# eixo principal vermelho, secundário ciano)
COR_CONTORNO = (0, 255, 255)
COR_ELIPSE = (255, 0, 255)
COR_EIXO_PRINCIPAL = (0, 0, 255)
COR_EIXO_SECUNDARIO = (255, 255, 0)
COR_CENTROIDE = (0, 0, 255)
COR_TEXTO = (255, 255, 255)
COR_AVISO = (0, 165, 255)

# Espessura e tamanho do texto proporcionais à largura do quadro:
# 2 px e fonte 0,6 num quadro de 960 px de largura (4 px e 1,2 a 1920 px, o
# quadro reduzido com ESCALA = 0,5; 8 px e 2,4 no original 3840 px).
# É só a referência do desenho: não depende do valor de ESCALA.
LARGURA_REF = 960

# O marcador é pequeno no quadro: no video1 a elipse dá a ≈ 38 e b ≈ 21 px a
# 1920 px, um marcador de ~66×36 px (~33×18 px a 960 px). Por isso
# os eixos vão além da elipse para não sumirem sob o contorno e o centroide,
# e o disco do centroide é pequeno (raio = espessura da linha) para não
# cobrir o marcador. Como a espessura acompanha a largura, a proporção entre
# desenho e marcador é a mesma em qualquer escala.
FATOR_EIXOS = 1.5          # meio-comprimento dos eixos desenhados = 1,5·a e 1,5·b
RAIO_CENTROIDE_ESP = 1.0   # raio do disco do centroide, em espessuras de linha
_SHIFT = 4                # desenho com precisão de 1/16 px
_F = 1 << _SHIFT


def _pt(u: float, v: float) -> tuple[int, int]:
    return int(round(u * _F)), int(round(v * _F))


def desenhar_overlay(quadro_bgr: np.ndarray, mascara: np.ndarray | None,
                     elipse: ElipseEquivalente | None = None,
                     pose: tuple[float, float, float] | None = None,
                     k: int | None = None) -> np.ndarray:
    """Desenha a etapa 4 sobre uma CÓPIA do quadro.

    Entradas
        quadro_bgr  quadro BGR (reduzido ou original).
        mascara     máscara do marcador no quadro reduzido, ou None se o
                    quadro foi inválido (aí só escreve "sem detecção").
        elipse      resultado de pose.elipse_equivalente(mascara); se None,
                    é calculado aqui.
        pose        (uc, vc, thetaI) para o texto, com uc, vc em 3840×2160.
                    Se None, o texto mostra só θI.
        k           índice do quadro, opcional, para o texto.
    Saída: novo quadro BGR, mesmo tamanho do de entrada.
    """
    saida = quadro_bgr.copy()
    if saida.ndim == 2:
        saida = cv2.cvtColor(saida, cv2.COLOR_GRAY2BGR)
    larg = saida.shape[1]
    esp = max(1, round(2 * larg / LARGURA_REF))
    fonte = 0.6 * larg / LARGURA_REF

    linhas_texto = [] if k is None else [f"k = {k}"]

    if mascara is None or not np.any(mascara):
        linhas_texto.append("sem deteccao")
        _escrever(saida, linhas_texto, fonte, esp, aviso=True)
        return saida

    if elipse is None:
        elipse = elipse_equivalente(mascara)

    # Fator entre a máscara e o quadro em que desenhamos
    s = larg / mascara.shape[1]
    _checar_proporcao(saida.shape[:2], mascara.shape[:2])

    def para_quadro(u, v):
        return (np.asarray(u) + 0.5) * s - 0.5, (np.asarray(v) + 0.5) * s - 0.5

    # Contorno externo do marcador
    contornos, _ = cv2.findContours((mascara != 0).astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contornos:
        cu, cv_ = para_quadro(c[:, 0, 0], c[:, 0, 1])
        pts = np.round(np.stack([cu, cv_], axis=1) * _F).astype(np.int32)
        cv2.polylines(saida, [pts], True, COR_CONTORNO, esp, cv2.LINE_AA, _SHIFT)

    uc, vc = para_quadro(elipse.u, elipse.v)
    a, b, th = elipse.a * s, elipse.b * s, elipse.theta
    eu = np.array([np.cos(th), np.sin(th)])      # eixo principal
    es = np.array([-np.sin(th), np.cos(th)])     # eixo secundário

    # Elipse equivalente (cv2.ellipse: ângulo em graus, mesmo sentido +u→+v)
    cv2.ellipse(saida, _pt(uc, vc), _pt(a, b), np.degrees(th), 0, 360,
                COR_ELIPSE, esp, cv2.LINE_AA, _SHIFT)
    # Eixos principal e secundário passando pelo centroide, além da elipse
    for e, r, cor in ((eu, FATOR_EIXOS * a, COR_EIXO_PRINCIPAL),
                      (es, FATOR_EIXOS * b, COR_EIXO_SECUNDARIO)):
        cv2.line(saida, _pt(uc - r * e[0], vc - r * e[1]),
                 _pt(uc + r * e[0], vc + r * e[1]), cor, esp, cv2.LINE_AA, _SHIFT)
    # Centroide: disco pequeno com borda branca fina, por cima dos eixos
    r_c = int(round(RAIO_CENTROIDE_ESP * esp * _F))
    cv2.circle(saida, _pt(uc, vc), r_c + _F, (255, 255, 255), -1, cv2.LINE_AA, _SHIFT)
    cv2.circle(saida, _pt(uc, vc), r_c, COR_CENTROIDE, -1, cv2.LINE_AA, _SHIFT)

    if pose is not None:
        linhas_texto.append(f"uc, vc = ({pose[0]:.1f}, {pose[1]:.1f}) px")
    linhas_texto.append(f"thetaI = {np.degrees(elipse.theta):+.1f} graus")
    linhas_texto.append(f"rho = {elipse.rho:.2f}")
    aviso = not elipse.orientacao_confiavel
    if aviso:
        linhas_texto.append("thetaI pouco confiavel (rho baixo)")
    _escrever(saida, linhas_texto, fonte, esp, aviso)
    return saida


def _checar_proporcao(forma_quadro, forma_mascara):
    """Levanta ValueError se quadro e máscara não tiverem a mesma proporção.

    A escala entre os dois sai da largura; se a altura não bater com ela (até
    1 px da máscara de arredondamento), o centroide vertical sairia errado.
    """
    (hq, wq), (hm, wm) = forma_quadro, forma_mascara
    s = wq / wm
    if abs(hm * s - hq) > s:
        raise ValueError(f"máscara {wm}×{hm} e quadro {wq}×{hq} com proporções "
                         "diferentes: a escala sai da largura e o v ficaria errado")


def _escrever(img, linhas, fonte, esp, aviso=False):
    """Texto no canto superior esquerdo, com contorno preto para ler em qualquer fundo."""
    y = int(28 * fonte / 0.6)
    passo = int(26 * fonte / 0.6)
    for i, txt in enumerate(linhas):
        cor = COR_AVISO if aviso and i == len(linhas) - 1 else COR_TEXTO
        org = (int(10 * fonte / 0.6), y + i * passo)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, (0, 0, 0), esp + 2, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fonte, cor, esp, cv2.LINE_AA)
