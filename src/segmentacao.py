"""Etapas 1–3 — leitura, segmentação, morfologia e seleção do marcador.

Responsável: Júlia.

Contrato com pose.py: `selecionar_marcador` devolve uma máscara binária
(uint8, 0/255) do TAMANHO DO QUADRO REDUZIDO contendo só o marcador, ou None
quando não houver detecção válida no quadro.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import pose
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

# Limpeza (limpar): abertura e fechamento com elemento 3×3 em cruz (o
# MORPH_ELLIPSE 3×3 do OpenCV é o "+" de 5 px) e, depois, remoção dos
# componentes pequenos. Medido nos 1035 quadros dos dois vídeos
# (ESCALA = 0,5), depois da segmentar():
#   - o marcador quase não tem buracos (até 5 px, em 66 dos 1035 quadros):
#     o fechamento 3×3 basta, e depois da limpar() não sobra nenhum;
#   - o que sobra além do marcador é pequeno: o LED vermelho do robô (até 33
#     px no video1 e 15 px no video2) e restos da cruz (até 5 px). O marcador
#     tem no mínimo 2177 px;
#   - a abertura que tiraria o LED (7×7) move o centroide até 0,9 mm e o θI
#     até 0,6°. Por isso o LED sai pelo filtro de área, que não toca no
#     marcador: a limpar() inteira move o centroide no máximo 0,29 mm e o θI
#     0,21°, e não sobra nada além do marcador em nenhum quadro.
# Medição: src/avaliar_morfologia.py e docs/morfologia.md.
TAMANHO_ELEMENTO = 3
# Área mínima de um componente em 3840×2160; numa máscara reduzida vale
# AREA_MIN_COMPONENTE_ORIGINAL · escala² (500 px a 0,5), com a escala tirada
# da largura da máscara. Fica 15 vezes acima
# do LED e 4 vezes abaixo do menor marcador.
AREA_MIN_COMPONENTE_ORIGINAL = 2000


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
    """Etapa 2: limpeza morfológica da máscara da segmentar().

    Entrada: máscara uint8 0/255 de um quadro 3840×2160 reduzido (ou não).
    Saída: máscara uint8 0/255 do mesmo tamanho, depois de abertura e
    fechamento com o elemento TAMANHO_ELEMENTO × TAMANHO_ELEMENTO em cruz e
    sem os componentes menores que AREA_MIN_COMPONENTE_ORIGINAL · escala² px.
    A escala vem da largura da máscara (largura / LARGURA_ORIGINAL), então
    a área mínima não depende de quem chama lembrar a escala. Por isso a
    máscara tem de ser a do quadro inteiro: levanta ValueError se ela não for
    exatamente 16:9 (a reduzir() só dá tamanhos inteiros, então a do quadro
    inteiro sempre é). Um recorte que por acaso seja 16:9 passa com a área
    mínima errada: não passe recortes.
    Não escolhe o marcador: os componentes grandes que sobrarem (ex.: a cruz)
    ficam para a selecionar_marcador().
    """
    altura, largura = mascara.shape[:2]
    if largura * ALTURA_ORIGINAL != altura * LARGURA_ORIGINAL:
        raise ValueError(f"limpar() espera a máscara do quadro inteiro (16:9); "
                         f"recebeu {largura} × {altura} px")
    elemento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TAMANHO_ELEMENTO, TAMANHO_ELEMENTO))
    limpa = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, elemento)
    limpa = cv2.morphologyEx(limpa, cv2.MORPH_CLOSE, elemento)
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(limpa, connectivity=8)
    escala = largura / LARGURA_ORIGINAL
    area_min = AREA_MIN_COMPONENTE_ORIGINAL * escala ** 2
    # apaga só dentro da caixa de cada componente pequeno: varrer o quadro
    # inteiro para cada um custaria ~9 ms, e quase sempre não há nenhum
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < area_min:
            caixa = limpa[y:y + h, x:x + w]
            caixa[rotulos[y:y + h, x:x + w] == i] = 0
    return limpa


@dataclass(frozen=True)
class Componente:
    """Um componente conexo da máscara, com o que a seleção do marcador usa.

    Coordenadas e áreas no quadro reduzido (px). `rotulo` é o valor do
    componente na matriz de rótulos que componentes() devolve.
    """

    rotulo: int
    area_px: int
    u: float                # centroide (px)
    v: float
    caixa: tuple            # (x, y, largura, altura) em px
    rho: float              # alongamento a/b da elipse equivalente (pose.elipse_equivalente)
    theta: float            # orientação da elipse (rad), (−π/2, π/2]
    solidez: float          # área / área do fecho convexo (1 = convexo; a cruz dá bem menos)
    retangularidade: float  # área / área do menor retângulo girado que o contém
    toca_borda: bool        # encosta na borda do quadro (marcador possivelmente cortado)


def componentes(mascara: np.ndarray) -> tuple[np.ndarray, list[Componente]]:
    """Etapa 2: componentes conexos (vizinhança 8) da máscara, do maior para o menor.

    Entrada: máscara uint8 0/255. Saída: (rotulos, lista), em que `rotulos` é
    a matriz int32 do cv2.connectedComponents (0 = fundo) e a lista traz um
    Componente por região. A máscara de um componente c é `rotulos == c.rotulo`.
    """
    n, rotulos, stats, _ = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    altura, largura = mascara.shape[:2]
    lista = []
    for i in range(1, n):
        x, y, w, h, area = (int(c) for c in stats[i])
        recorte = (rotulos[y:y + h, x:x + w] == i).astype(np.uint8)
        e = pose.elipse_equivalente(recorte)
        contornos, _ = cv2.findContours(recorte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pontos = np.vstack(contornos)
        # áreas do fecho e do retângulo contadas em pixels (rasterizadas), para
        # comparar com `area` na mesma unidade: um componente de 1 px dá 1, não 0
        fecho = np.zeros_like(recorte)
        cv2.fillPoly(fecho, [cv2.convexHull(pontos)], 1)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pontos)
        lista.append(Componente(
            rotulo=i, area_px=area, u=x + e.u, v=y + e.v, caixa=(x, y, w, h),
            rho=e.rho, theta=e.theta,
            solidez=area / max(int(fecho.sum()), area),
            retangularidade=area / max((rw + 1) * (rh + 1), area),
            toca_borda=x == 0 or y == 0 or x + w == largura or y + h == altura,
        ))
    lista.sort(key=lambda c: c.area_px, reverse=True)
    return rotulos, lista


def selecionar_marcador(mascara: np.ndarray, estado: dict | None) -> tuple[np.ndarray | None, dict]:
    """Etapa 3: escolhe o componente do marcador e rejeita a cruz do piso.

    `estado` guarda o que for útil do quadro anterior (ex.: último centroide).
    Retorna (mascara_do_marcador ou None, novo_estado).
    """
    raise NotImplementedError  # TODO(Júlia)
