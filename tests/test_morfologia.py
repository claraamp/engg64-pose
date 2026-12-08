import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import pose  # noqa: E402
import segmentacao  # noqa: E402

FORMA = (1080, 1920)  # quadro reduzido a 0,5


def _marcador(m, centro=(800.3, 500.6), tamanho=(66, 36), theta=30.0):
    pontos = cv2.boxPoints((centro, tamanho, theta))
    cv2.fillPoly(m, [np.round(pontos * 16).astype(np.int32)], 255, cv2.LINE_8, shift=4)
    return m


def test_limpar_tira_ponto_e_led_e_mantem_marcador():
    m = _marcador(np.zeros(FORMA, np.uint8))
    m[100, 100] = 255                      # ponto isolado
    m[300:306, 1200:1206] = 255            # "LED" de 6 × 6 px = 36 px
    limpa = segmentacao.limpar(m)
    _, comps = segmentacao.componentes(limpa)
    assert len(comps) == 1
    assert limpa[100, 100] == 0 and limpa[303, 1203] == 0


def test_limpar_fecha_buraco_pequeno():
    m = _marcador(np.zeros(FORMA, np.uint8))
    m[500, 800] = 0                        # buraco de 1 px no meio
    assert segmentacao.limpar(m)[500, 800] == 255


def test_limpar_quase_nao_mexe_na_pose_do_marcador():
    m = _marcador(np.zeros(FORMA, np.uint8))
    antes = pose.elipse_equivalente(m)
    depois = pose.elipse_equivalente(segmentacao.limpar(m))
    assert np.hypot(depois.u - antes.u, depois.v - antes.v) < 0.1
    assert abs(np.degrees(depois.theta - antes.theta)) < 0.2


def test_limpar_area_minima_vem_do_tamanho_da_mascara():
    # 300 px: abaixo do mínimo a 0,5 (500 px), acima a 0,25 (125 px)
    m = np.zeros(FORMA, np.uint8)
    m[100:115, 100:120] = 255
    assert not segmentacao.limpar(m).any()
    assert segmentacao.limpar(m[:540, :960]).any()     # máscara de 960 × 540: escala 0,25
    # 4K: o mínimo é 2000 px; 1500 px saem, 2400 px ficam
    m = np.zeros((2160, 3840), np.uint8)
    m[100:130, 100:150] = 255
    m[500:540, 500:560] = 255
    limpa = segmentacao.limpar(m)
    assert not limpa[115, 125] and limpa[520, 530]


def test_limpar_mascara_vazia():
    m = np.zeros(FORMA, np.uint8)
    limpa = segmentacao.limpar(m)
    assert limpa.shape == FORMA and limpa.dtype == np.uint8 and not limpa.any()


def test_componentes_ordem_e_rotulos():
    m = np.zeros(FORMA, np.uint8)
    m[10:20, 10:20] = 255                  # 100 px
    m[100:140, 200:260] = 255              # 2400 px
    rotulos, comps = segmentacao.componentes(m)
    assert [c.area_px for c in comps] == [2400, 100]
    assert np.count_nonzero(rotulos == comps[0].rotulo) == 2400
    assert comps[0].caixa == (200, 100, 60, 40)
    assert (comps[0].u, comps[0].v) == pytest.approx((229.5, 119.5))


def test_componentes_forma_do_marcador_e_da_cruz():
    m = _marcador(np.zeros(FORMA, np.uint8), centro=(400, 400))
    # cruz: duas barras de 90 × 20 px
    m[690:710, 1355:1445] = 255
    m[655:745, 1390:1410] = 255
    _, comps = segmentacao.componentes(m)
    marcador = min(comps, key=lambda c: abs(c.u - 400))
    cruz = min(comps, key=lambda c: abs(c.u - 1400))
    assert marcador.rho == pytest.approx(66 / 36, rel=0.05)
    assert marcador.theta == pytest.approx(np.radians(30), abs=np.radians(1))
    assert marcador.solidez > 0.97 and marcador.retangularidade > 0.9
    assert cruz.rho == pytest.approx(1.0, abs=0.05)
    # o menor retângulo da cruz fica a 45° (área ~6050 px, não 90 × 90)
    assert cruz.solidez < 0.6 and cruz.retangularidade < 0.6
    assert not marcador.toca_borda


def test_componentes_toca_borda():
    m = np.zeros(FORMA, np.uint8)
    m[1060:1080, 500:560] = 255            # cortado na borda inferior
    _, comps = segmentacao.componentes(m)
    assert comps[0].toca_borda


def test_componentes_mascara_vazia():
    rotulos, comps = segmentacao.componentes(np.zeros(FORMA, np.uint8))
    assert comps == [] and not rotulos.any()


def test_limpar_nao_altera_a_entrada():
    m = _marcador(np.zeros(FORMA, np.uint8))
    m[300:306, 1200:1206] = 255
    copia = m.copy()
    segmentacao.limpar(m)
    assert np.array_equal(m, copia)


@pytest.mark.parametrize("forma", [(100, 200), (1081, 1920), (1080, 1921)])
def test_limpar_recusa_mascara_que_nao_e_do_quadro_inteiro(forma):
    # 200 × 100: escala 0,052 pela largura e 0,046 pela altura, perto o bastante
    # para passar numa tolerância de 0,01; os outros erram por 1 px
    with pytest.raises(ValueError, match="quadro inteiro"):
        segmentacao.limpar(np.zeros(forma, np.uint8))
