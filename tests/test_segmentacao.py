import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import escolher_escala  # noqa: E402
import pose  # noqa: E402
import segmentacao  # noqa: E402
from convencoes import ALTURA_ORIGINAL, LARGURA_ORIGINAL  # noqa: E402

VERMELHO = (40, 40, 220)  # BGR


def _quadro_com_marcador(theta_graus=30.0, centro=(2000.3, 1100.7), tamanho=(140, 80)):
    """Quadro 3840×2160 cinza com um retângulo vermelho girado de θ graus."""
    q = np.full((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), 90, np.uint8)
    pontos = cv2.boxPoints((centro, tamanho, theta_graus))
    cv2.fillPoly(q, [np.round(pontos * 16).astype(np.int32)], VERMELHO, cv2.LINE_8, shift=4)
    return q


@pytest.mark.parametrize("escala, tamanho", [(0.5, (1080, 1920)), (0.25, (540, 960)),
                                             (0.2, (432, 768)), (0.125, (270, 480))])
def test_reduzir_tamanho(escala, tamanho):
    q = np.zeros((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), np.uint8)
    r = segmentacao.reduzir(q, escala)
    assert r.shape == (*tamanho, 3) and r.dtype == np.uint8


def test_reduzir_escala_1_devolve_o_quadro():
    q = np.zeros((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), np.uint8)
    assert segmentacao.reduzir(q, 1) is q


def test_reduzir_falha_com_quadro_de_outro_tamanho():
    with pytest.raises(ValueError, match="1920 × 1080"):
        segmentacao.reduzir(np.zeros((1080, 1920, 3), np.uint8), 0.25)


@pytest.mark.parametrize("escala", [0.33, 0, 1.5])
def test_reduzir_falha_com_escala_invalida(escala):
    with pytest.raises(ValueError):
        segmentacao.reduzir(np.zeros((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), np.uint8), escala)


@pytest.mark.parametrize("escala", [0.5, 0.25])
@pytest.mark.parametrize("theta", [-60.0, 0.0, 30.0, 89.0])
def test_reduzir_preserva_centroide_e_theta(escala, theta):
    # O centroide volta para 3840×2160 com para_original() (dentro de pose_imagem).
    q = _quadro_com_marcador(theta)
    ref = pose.pose_imagem(escolher_escala.mascara_marcador(q), 1.0)
    red = pose.pose_imagem(escolher_escala.mascara_marcador(segmentacao.reduzir(q, escala)), escala)
    assert red[0] == pytest.approx(ref[0], abs=1.0)
    assert red[1] == pytest.approx(ref[1], abs=1.0)
    dtheta = np.degrees(abs(red[2] - ref[2])) % 180
    assert min(dtheta, 180 - dtheta) < 1.0


def test_mascara_marcador_pega_o_maior_componente():
    q = _quadro_com_marcador(0.0, centro=(1000, 500))
    cv2.rectangle(q, (3000, 1500), (3040, 1540), VERMELHO, -1)  # mancha vermelha menor
    m = escolher_escala.mascara_marcador(q)
    _, rotulos = cv2.connectedComponents(m)
    assert rotulos.max() == 1 and m[500, 1000] == 255 and m[1520, 3020] == 0
    assert escolher_escala.mascara_marcador(np.zeros((48, 64, 3), np.uint8)) is None


def test_eixo_menor_de_um_retangulo():
    # retângulo de lado menor h: elipse equivalente com eixo menor 2h/√3
    m = np.zeros((300, 400), np.uint8)
    cv2.rectangle(m, (100, 120), (239, 179), 255, -1)  # 140 × 60 px
    assert escolher_escala.eixo_menor(m) == pytest.approx(2 * 60 / np.sqrt(3), rel=0.01)


def test_medir_video_registra_quadro_sem_marcador(tmp_path):
    # quadro 0 sem marcador, quadro 1 com marcador
    caminho = str(tmp_path / "dois_quadros.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (LARGURA_ORIGINAL, ALTURA_ORIGINAL))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    w.write(np.full((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), 90, np.uint8))
    w.write(_quadro_com_marcador())
    w.release()
    df = escolher_escala.medir_video(caminho, np.eye(3), escalas=(0.5,), passo=1)
    r = escolher_escala.resumo(df)
    assert r.loc[("dois_quadros", 1.0), "quadros"] == 2
    assert r.loc[("dois_quadros", 1.0), "sem_marcador"] == 1
    assert r.loc[("dois_quadros", 0.5), "sem_marcador"] == 0
    assert "**dois_quadros** (2 quadros)" in escolher_escala.tabela_markdown(r)


def _cor(bgr, tamanho=(8, 8)):
    return np.full((*tamanho, 3), bgr, np.uint8)


def test_segmentar_formato_da_mascara():
    q = _quadro_com_marcador()
    for metodo in ("diferenca", "hsv"):
        m = segmentacao.segmentar(segmentacao.reduzir(q, 0.5), metodo)
        assert m.shape == (1080, 1920) and m.dtype == np.uint8
        assert set(np.unique(m)) == {0, 255}


@pytest.mark.parametrize("metodo", ["diferenca", "hsv"])
@pytest.mark.parametrize("bgr, esperado", [
    (VERMELHO, 255),          # marcador
    ((90, 90, 90), 0),        # piso cinza
    ((255, 255, 255), 0),     # reflexo saturado
    ((240, 235, 250), 0),     # reflexo levemente rosado
    ((0, 255, 255), 0),       # amarelo
    ((255, 255, 0), 0),       # g e b acima de r: não pode dar a volta no uint8
])
def test_segmentar_cores(metodo, bgr, esperado):
    assert np.all(segmentacao.segmentar(_cor(bgr), metodo) == esperado)


def test_segmentar_diferenca_no_limiar():
    t = segmentacao.LIMIAR_VERMELHO
    assert np.all(segmentacao.segmentar(_cor((50, 50, 50 + t)), "diferenca") == 0)
    assert np.all(segmentacao.segmentar(_cor((50, 50, 51 + t)), "diferenca") == 255)


def test_segmentar_rejeita_cor_da_cruz():
    # cor típica da cruz do piso: r − max(g, b) ≈ 68 (mediana medida)
    assert np.all(segmentacao.segmentar(_cor((110, 105, 178)), "diferenca") == 0)


@pytest.mark.parametrize("matiz, esperado", [(2, 255), (178, 255), (15, 0), (90, 0)])
def test_segmentar_hsv_dos_dois_lados_do_zero(matiz, esperado):
    bgr = cv2.cvtColor(np.uint8([[[matiz, 220, 200]]]), cv2.COLOR_HSV2BGR)[0, 0]
    assert np.all(segmentacao.segmentar(_cor(tuple(int(c) for c in bgr)), "hsv") == esperado)


def test_segmentar_metodo_desconhecido():
    with pytest.raises(ValueError, match="desconhecido"):
        segmentacao.segmentar(_cor((0, 0, 0)), "lab")
