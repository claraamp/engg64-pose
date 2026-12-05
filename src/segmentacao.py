"""Etapas 1–3 — leitura, segmentação, morfologia e seleção do marcador.

Responsável: Júlia.

Contrato com pose.py: `selecionar_marcador` devolve uma máscara binária
(uint8, 0/255) do TAMANHO DO QUADRO REDUZIDO contendo só o marcador, ou None
quando não houver detecção válida no quadro.
"""

from __future__ import annotations

import cv2
import numpy as np

from convencoes import ALTURA_ORIGINAL, LARGURA_ORIGINAL

# Interpolação da redução: INTER_AREA faz a média dos pixels que caem em cada
# pixel reduzido, o que casa com a convenção de centro de pixel de
# para_original(). INTER_NEAREST pega um pixel do canto e desloca o centroide
# (~1,5 mm a 0,25). A 0,5 INTER_AREA e INTER_LINEAR dão o mesmo resultado; para
# escalas menores, INTER_AREA também evita pular pixels.
INTERPOLACAO_REDUCAO = cv2.INTER_AREA


def reduzir(quadro_bgr: np.ndarray, escala: float) -> np.ndarray:
    """Etapa 1: redimensiona o quadro 3840×2160 pelo fator `escala`.

    Entrada: quadro BGR uint8 em 3840×2160 e escala em (0, 1]. Saída: quadro
    BGR uint8 com round(3840·escala) × round(2160·escala) px.
    Levanta ValueError se o quadro não for 3840×2160 (a H_L só vale nessa
    resolução) ou se a escala não der um tamanho inteiro nos dois eixos: o
    para_original() supõe o mesmo fator exato em u e v.
    Com escala 1 devolve o próprio quadro de entrada, não uma cópia: desenhar
    sobre o resultado altera o quadro original.
    """
    altura, largura = quadro_bgr.shape[:2]
    if (largura, altura) != (LARGURA_ORIGINAL, ALTURA_ORIGINAL):
        raise ValueError(f"quadro com {largura} × {altura} px; esperado "
                         f"{LARGURA_ORIGINAL} × {ALTURA_ORIGINAL} px")
    if not 0 < escala <= 1:
        raise ValueError(f"escala {escala} fora de (0, 1]")
    if escala == 1:
        return quadro_bgr
    nova_largura, nova_altura = LARGURA_ORIGINAL * escala, ALTURA_ORIGINAL * escala
    if max(abs(nova_largura - round(nova_largura)), abs(nova_altura - round(nova_altura))) > 1e-6:
        raise ValueError(f"escala {escala} dá {nova_largura:g} × {nova_altura:g} px, "
                         "tamanho não inteiro")
    return cv2.resize(quadro_bgr, (round(nova_largura), round(nova_altura)),
                      interpolation=INTERPOLACAO_REDUCAO)


def segmentar(quadro_bgr: np.ndarray) -> np.ndarray:
    """Etapa 2: máscara binária (uint8, 0/255) dos pixels vermelhos."""
    raise NotImplementedError  # TODO(Júlia)


def limpar(mascara: np.ndarray) -> np.ndarray:
    """Etapa 2: abertura/fechamento morfológico."""
    raise NotImplementedError  # TODO(Júlia)


def selecionar_marcador(mascara: np.ndarray, estado: dict | None) -> tuple[np.ndarray | None, dict]:
    """Etapa 3: escolhe o componente do marcador e rejeita a cruz do piso.

    `estado` guarda o que for útil do quadro anterior (ex.: último centroide).
    Retorna (mascara_do_marcador ou None, novo_estado).
    """
    raise NotImplementedError  # TODO(Júlia)
