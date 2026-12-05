"""Etapas 4–5 — pose na imagem, homografia e continuidade angular.

Responsável: Clara.

Entrada: máscara do marcador no quadro reduzido (saída de segmentacao.py).
Saída: valores das colunas uc_px, vc_px, thetaI_rad, XW_mm, YW_mm, psi_rad.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from convencoes import ESCALA, para_original, wrap_pi

# Abaixo deste alongamento ρ = a/b a região é quase circular e θI não é
# confiável (μ20 ≈ μ02 e μ11 ≈ 0: o eixo principal fica indefinido).
# ρ medido pela Amanda em 1 de cada 3 quadros, com ESCALA = 0,5 (revisão do #6):
#     marcador, video1 (225 quadros)          1,81 – 2,02
#     marcador, video2 (120 quadros)          1,90 – 1,99
#     cruz do piso inteira                    1,07 – 1,10
#     cruz pela metade, sob o robô (video2)   ≈ 1,38
# O limiar 1,2 serve só para dizer se o θI é confiável. NÃO o use para
# separar o marcador da cruz na seleção (etapa 3): a cruz pela metade passa
# de 1,2. Para isso, algo como 1,6 separa os dois casos com folga.
# Não descarta nada e a pose_imagem() NÃO avisa: o limiar só é usado em
# ElipseEquivalente.orientacao_confiavel, que o overlay e o testar_momentos
# mostram. Quem chama só a pose_imagem() e quer checar o θI deve chamar
# elipse_equivalente() e olhar orientacao_confiavel. Quem decide rejeitar o
# quadro é a etapa 3 / main.py.
RHO_MIN_ORIENTACAO = 1.2


@dataclass(frozen=True)
class ElipseEquivalente:
    """Momentos da máscara e a elipse equivalente (Corke, Seção 12.1.3.3).

    Tudo nas coordenadas da MÁSCARA (quadro reduzido), em px.
    θ em rad, a partir de +u no sentido de +v, em (−π/2, π/2].
    """

    m00: float      # área (px²)
    u: float        # centroide u = m10/m00
    v: float        # centroide v = m01/m00
    mu20: float
    mu02: float
    mu11: float
    a: float        # semi-eixo maior = √(4λ1/m00)
    b: float        # semi-eixo menor = √(4λ2/m00)
    theta: float    # ½·atan2(2μ11, μ20 − μ02)

    @property
    def rho(self) -> float:
        """Alongamento ρ = √(λ1/λ2) = a/b.

        inf para uma linha de 1 px de largura (b = 0, a > 0); nan para um
        único pixel (a = b = 0), que não tem orientação. Com nan,
        orientacao_confiavel dá False.
        """
        if self.a == 0:
            return float("nan")
        return self.a / self.b if self.b > 0 else float("inf")

    @property
    def orientacao_confiavel(self) -> bool:
        return self.rho >= RHO_MIN_ORIENTACAO


def elipse_equivalente(mascara: np.ndarray) -> ElipseEquivalente:
    """Etapa 4: momentos até 2ª ordem e elipse equivalente de uma máscara.

    Entrada: máscara 2D (qualquer pixel ≠ 0 conta como 1; uint8, bool…).
    Saída: ElipseEquivalente nas coordenadas da própria máscara.
    """
    mascara = np.asarray(mascara)
    if mascara.ndim != 2:
        raise ValueError(f"Máscara deve ser 2D, veio {mascara.shape}")
    m = cv2.moments((mascara != 0).astype(np.uint8), binaryImage=True)
    m00 = m["m00"]
    if m00 == 0:
        raise ValueError("Máscara vazia")
    mu20, mu02, mu11 = m["mu20"], m["mu02"], m["mu11"]

    # Autovalores de J = [[μ20, μ11], [μ11, μ02]] em forma fechada (λ1 ≥ λ2)
    media = (mu20 + mu02) / 2
    raio = np.hypot((mu20 - mu02) / 2, mu11)
    lam1, lam2 = media + raio, max(media - raio, 0.0)

    theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
    if theta <= -np.pi / 2:  # garante (−π/2, π/2]
        theta += np.pi

    return ElipseEquivalente(
        m00=float(m00), u=m["m10"] / m00, v=m["m01"] / m00,
        mu20=float(mu20), mu02=float(mu02), mu11=float(mu11),
        a=float(np.sqrt(4 * lam1 / m00)), b=float(np.sqrt(4 * lam2 / m00)),
        theta=float(theta),
    )


def pose_imagem(mascara: np.ndarray, escala: float = ESCALA) -> tuple[float, float, float]:
    """Etapa 4: centroide e orientação da elipse equivalente.

    Entrada: máscara do marcador no quadro reduzido por `escala`.
    Retorna (uc, vc, thetaI): uc, vc em px na resolução ORIGINAL 3840×2160;
    thetaI em rad, (−π/2, π/2] (θI não muda com escala uniforme).
    Não checa o alongamento: com ρ < RHO_MIN_ORIENTACAO o thetaI sai mesmo
    assim, sem aviso. Para saber se ele é confiável, use
    elipse_equivalente(mascara).orientacao_confiavel.
    """
    e = elipse_equivalente(mascara)
    uc, vc = para_original(e.u, e.v, escala)
    return float(uc), float(vc), e.theta


def imagem_para_mundo(u, v, H: np.ndarray):
    """Ponto(s) da imagem original -> plano do chão (mm), via H⁻¹ e normalização."""
    Hinv = np.linalg.inv(H)
    p = Hinv @ np.vstack([np.atleast_1d(u), np.atleast_1d(v), np.ones(np.size(u))])
    return p[0] / p[2], p[1] / p[2]


def pose_mundo(uc: float, vc: float, thetaI: float, H: np.ndarray, d_px: float = 50.0):
    """Etapa 5: (XW, YW) do centroide e ψ por dois pontos (Eqs. 4–6).

    O segundo ponto fica a `d_px` pixels do centroide na direção θI.
    O ψ devolvido ainda tem ambiguidade de 180° (ver resolver_ambiguidade).
    """
    # TODO(Clara, até 24/11): conferir com as Eqs. 4–6 do enunciado.
    u2 = uc + d_px * np.cos(thetaI)
    v2 = vc + d_px * np.sin(thetaI)
    X, Y = imagem_para_mundo([uc, u2], [vc, v2], H)
    psi = np.arctan2(Y[1] - Y[0], X[1] - X[0])
    return float(X[0]), float(Y[0]), float(wrap_pi(psi))


def resolver_ambiguidade(psi: float, psi_anterior: float | None, psi_inicial: float | None = None) -> float:
    """Escolhe entre ψ e ψ + π o mais próximo da referência.

    Referência = ψ do último quadro válido; no 1º quadro válido, `psi_inicial`
    (frente do robô definida à mão). TODO(Clara, até 29/11): tratar sequências
    longas de quadros inválidos.
    """
    ref = psi_anterior if psi_anterior is not None else psi_inicial
    if ref is None:
        return float(wrap_pi(psi))
    candidatos = np.array([psi, psi + np.pi])
    dist = np.abs(wrap_pi(candidatos - ref))
    return float(wrap_pi(candidatos[np.argmin(dist)]))
