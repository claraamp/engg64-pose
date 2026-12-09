import dataclasses
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import segmentacao  # noqa: E402

FORMA = (1080, 1920)  # quadro reduzido a 0,5


def _marcador(m, centro=(800.3, 500.6), tamanho=(66, 36), theta=30.0):
    pontos = cv2.boxPoints((centro, tamanho, theta))
    cv2.fillPoly(m, [np.round(pontos * 16).astype(np.int32)], 255, cv2.LINE_8, shift=4)
    return m


def _cruz(m, centro=(1300, 600), braco=90, largura=22):
    u, v = centro
    m[v - largura // 2:v + largura // 2, u - braco // 2:u + braco // 2] = 255
    m[v - braco // 2:v + braco // 2, u - largura // 2:u + largura // 2] = 255
    return m


def _selecionar(m, estado=None):
    limpa, rotulos, lista = segmentacao.limpar_e_listar(m)
    return segmentacao.selecionar_marcador(limpa, estado, (rotulos, lista))


def test_marcador_sozinho():
    m = _marcador(np.zeros(FORMA, np.uint8))
    marcador, estado = _selecionar(m)
    assert marcador.shape == FORMA and marcador.dtype == np.uint8
    assert np.array_equal(marcador > 0, segmentacao.limpar(m) > 0)
    assert estado["motivo"] == "" and estado["n_candidatos"] == 1
    assert np.hypot(estado["centroide"][0] - 800.3, estado["centroide"][1] - 500.6) < 0.5


def test_rejeita_cruz_maior_que_o_marcador():
    m = _marcador(np.zeros(FORMA, np.uint8))
    _cruz(m)
    _, lista = segmentacao.componentes(m)
    assert lista[0].area_px > lista[1].area_px            # a cruz é o maior componente
    marcador, estado = _selecionar(m)
    assert marcador[500, 800] == 255 and marcador[600, 1300] == 0
    assert estado["n_candidatos"] == 1


def test_so_a_cruz_da_quadro_invalido_com_motivo():
    m = _cruz(np.zeros(FORMA, np.uint8))
    marcador, estado = _selecionar(m)
    assert marcador is None and estado["motivo"] == "rho"


def test_led_sozinho_nao_vira_marcador():
    # sem a limpar(), o LED de 6 × 6 px chega à seleção e cai pela área
    m = np.zeros(FORMA, np.uint8)
    m[300:306, 1200:1206] = 255
    marcador, estado = segmentacao.selecionar_marcador(m, None)
    assert marcador is None and estado["motivo"] == "area"


def test_marcador_na_borda_e_invalido():
    m = _marcador(np.zeros(FORMA, np.uint8), centro=(1910.0, 500.0), theta=0.0)
    marcador, estado = _selecionar(m)
    assert marcador is None and estado["motivo"] == "borda"


def test_mascara_vazia_guarda_o_ultimo_centroide():
    marcador, estado = _selecionar(np.zeros(FORMA, np.uint8), {"centroide": (10.0, 20.0)})
    assert marcador is None and estado["motivo"] == "sem_componente"
    assert estado["centroide"] == (10.0, 20.0) and estado["n_candidatos"] == 0


def test_dois_candidatos_desempata_pelo_quadro_anterior():
    m = _marcador(np.zeros(FORMA, np.uint8), centro=(500.0, 500.0), tamanho=(70, 38))
    _marcador(m, centro=(1400.0, 500.0), tamanho=(66, 36))
    marcador, estado = _selecionar(m)                       # sem anterior: o maior
    assert marcador[500, 500] == 255 and estado["n_candidatos"] == 2
    marcador, _ = _selecionar(m, {"centroide": (1390.0, 505.0)})
    assert marcador[500, 1400] == 255 and marcador[500, 500] == 0


def test_preenche_buraco_grande():
    m = _marcador(np.zeros(FORMA, np.uint8))
    m[497:504, 795:806] = 0                                 # 7 × 11 px: o fechamento 3×3 não fecha
    assert segmentacao.limpar(m)[500, 800] == 0
    marcador, _ = _selecionar(m)
    assert marcador[500, 800] == 255


def test_listados_da_o_mesmo_que_calcular_de_novo():
    m = _marcador(np.zeros(FORMA, np.uint8))
    _cruz(m)
    m[300:306, 1200:1206] = 255
    limpa = segmentacao.limpar(m)
    a, ea = _selecionar(m, {"centroide": (800.0, 500.0)})
    b, eb = segmentacao.selecionar_marcador(limpa, {"centroide": (800.0, 500.0)})
    assert np.array_equal(a, b) and ea == eb


def test_limpar_e_listar_igual_a_limpar_e_componentes():
    m = _marcador(np.zeros(FORMA, np.uint8))
    _cruz(m)
    m[100, 100] = 255
    m[300:306, 1200:1206] = 255
    limpa, rotulos, lista = segmentacao.limpar_e_listar(m)
    assert np.array_equal(limpa, segmentacao.limpar(m))
    _, esperada = segmentacao.componentes(limpa)
    sem_rotulo = [dataclasses.replace(c, rotulo=0) for c in lista]
    assert sem_rotulo == [dataclasses.replace(c, rotulo=0) for c in esperada]
    for c in lista:                                         # os rótulos batem com a máscara limpa
        assert ((rotulos == c.rotulo).sum() == c.area_px)
    assert np.array_equal(rotulos > 0, limpa > 0)


def test_mascara_4k():
    m = _marcador(np.zeros((2160, 3840), np.uint8), centro=(1600.0, 1000.0), tamanho=(132, 72))
    marcador, estado = _selecionar(m)
    assert marcador is not None and estado["motivo"] == ""


def test_recusa_mascara_que_nao_e_do_quadro_inteiro():
    with pytest.raises(ValueError, match="quadro inteiro"):
        segmentacao.selecionar_marcador(np.zeros((100, 200), np.uint8), None)


def _componente_valido(**mudancas):
    c = segmentacao.Componente(rotulo=1, area_px=2300, u=800.0, v=500.0, caixa=(760, 470, 80, 60),
                               rho=1.9, theta=0.5, solidez=0.96, retangularidade=0.92, toca_borda=False)
    return dataclasses.replace(c, **mudancas)


@pytest.mark.parametrize("mudancas, motivo", [
    ({}, ""),
    ({"toca_borda": True}, "borda"),
    ({"area_px": 1400}, "area"),
    ({"area_px": 3600}, "area"),
    ({"rho": 1.4}, "rho"),
    ({"rho": float("nan")}, "rho"),
    ({"solidez": 0.8}, "solidez"),
    ({"retangularidade": 0.6}, "retangularidade"),
])
def test_motivo_rejeicao(mudancas, motivo):
    assert segmentacao.motivo_rejeicao(_componente_valido(**mudancas), 0.5) == motivo
    assert motivo in ("",) + segmentacao.MOTIVOS_REJEICAO
