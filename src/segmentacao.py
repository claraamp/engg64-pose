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

# Segmentação: r − max(g, b) > LIMIAR_VERMELHO. A diferença não depende do
# brilho Y (docs/escala.md), então reflexo e sombra mexem pouco nela. O que
# compete com o marcador é a cruz vermelha do piso, mais rosada: em 104
# quadros dos dois vídeos (1 a cada 10, ESCALA = 0,5), a diferença no interior
# do marcador tem p5 de 99, e na cruz tem p99 de 81 e máximo de 91.
# Com 85, o marcador mantém 99,4% do interior e a cruz fica com 0,01% dos
# pixels; com 80, a cruz ainda põe 3% (componentes de até ~280 px).
# Otsu não serve: o marcador é ~0,1% do quadro e o limiar sai em ~40, o que
# traz a cruz inteira. Medição e figuras: src/comparar_segmentacao.py e
# docs/segmentacao.md.
LIMIAR_VERMELHO = 85

# Alternativa em HSV (OpenCV: H em 0–179, S e V em 0–255), mantida para a
# comparação. O matiz não separa a cruz (os dois ficam em H ≈ 0); só S separa,
# e para tirar a cruz é preciso S ≥ 160, que corta em média 15% do interior
# do marcador por quadro (mediana 9%, até 52% num quadro). S e V também
# dependem do brilho, que vem em 3840×2160.
HSV_H_MAX = 5      # vermelho de 0 a 5 ...
HSV_H_MIN = 175    # ... e de 175 a 179
HSV_S_MIN = 160
HSV_V_MIN = 80

METODO_SEGMENTACAO = "diferenca"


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


def segmentar(quadro_bgr: np.ndarray, metodo: str = METODO_SEGMENTACAO) -> np.ndarray:
    """Etapa 2: máscara binária dos pixels vermelhos.

    Entrada: quadro BGR uint8 (já reduzido) e o método, "diferenca"
    (r − max(g, b) > LIMIAR_VERMELHO, o padrão) ou "hsv" (alternativa, ver
    HSV_*). Saída: máscara uint8 0/255 do tamanho do quadro.
    A máscara ainda tem os restos que a limpar() e a selecionar_marcador()
    tratam (pontos isolados, pedaços da cruz do piso).
    """
    if metodo == "diferenca":
        # fatias do numpy em vez de cv2.split, que copia os canais (~8 ms contra ~5 ms)
        b, g, r = quadro_bgr[..., 0], quadro_bgr[..., 1], quadro_bgr[..., 2]
        # cv2.subtract satura em 0: onde g ou b passa de r, a diferença fica 0
        # em vez de dar a volta no uint8
        diferenca = cv2.subtract(r, cv2.max(g, b))
        return cv2.compare(diferenca, LIMIAR_VERMELHO, cv2.CMP_GT)
    if metodo == "hsv":
        hsv = cv2.cvtColor(quadro_bgr, cv2.COLOR_BGR2HSV)
        # o vermelho fica dos dois lados do 0 do matiz (0–179 no OpenCV)
        baixo = cv2.inRange(hsv, (0, HSV_S_MIN, HSV_V_MIN), (HSV_H_MAX, 255, 255))
        alto = cv2.inRange(hsv, (HSV_H_MIN, HSV_S_MIN, HSV_V_MIN), (179, 255, 255))
        return cv2.bitwise_or(baixo, alto)
    raise ValueError(f"método de segmentação desconhecido: {metodo!r} (use 'diferenca' ou 'hsv')")


def limpar(mascara: np.ndarray) -> np.ndarray:
    """Etapa 2: abertura/fechamento morfológico."""
    raise NotImplementedError  # TODO(Júlia)


def selecionar_marcador(mascara: np.ndarray, estado: dict | None) -> tuple[np.ndarray | None, dict]:
    """Etapa 3: escolhe o componente do marcador e rejeita a cruz do piso.

    `estado` guarda o que for útil do quadro anterior (ex.: último centroide).
    Retorna (mascara_do_marcador ou None, novo_estado).
    """
    raise NotImplementedError  # TODO(Júlia)
