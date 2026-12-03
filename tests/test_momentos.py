"""Etapa 4 com máscaras feitas à mão: momentos, elipse equivalente e sobreposição."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import pose  # noqa: E402
from convencoes import para_original  # noqa: E402
from overlay import desenhar_overlay  # noqa: E402


def _elipse(centro, semi_eixos, graus, forma=(540, 960)):
    m = np.zeros(forma, np.uint8)
    cv2.ellipse(m, centro, semi_eixos, graus, 0, 360, 255, -1)
    return m


def _retangulo(centro, tamanho, graus, forma=(540, 960)):
    m = np.zeros(forma, np.uint8)
    cv2.fillPoly(m, [np.round(cv2.boxPoints((centro, tamanho, graus))).astype(np.int32)], 255)
    return m


def test_area_e_centroide_de_retangulo_alinhado():
    m = np.zeros((540, 960), np.uint8)
    m[100:150, 200:320] = 255            # 120 × 50, centro em (259,5; 124,5)
    e = pose.elipse_equivalente(m)
    assert e.m00 == 120 * 50
    assert np.isclose(e.u, 259.5) and np.isclose(e.v, 124.5)
    assert np.isclose(e.theta, 0.0)
    assert np.isclose(e.mu11, 0.0)


def test_mascara_0_1_e_bool_dao_o_mesmo_que_0_255():
    m = _retangulo((400, 300), (150, 40), 25)
    e255 = pose.elipse_equivalente(m)
    e01 = pose.elipse_equivalente(m // 255)
    ebool = pose.elipse_equivalente(m > 0)
    assert e255 == e01 == ebool


@pytest.mark.parametrize("graus", [0, 20, -45, 70, -80])
def test_elipse_desenhada_recupera_semi_eixos_e_angulo(graus):
    e = pose.elipse_equivalente(_elipse((480, 270), (150, 50), graus))
    assert np.isclose(e.a, 150, rtol=0.02) and np.isclose(e.b, 50, rtol=0.03)
    assert np.isclose(np.degrees(e.theta), graus, atol=0.5)
    assert np.isclose(e.rho, 3.0, rtol=0.05)


def test_theta_formula_fechada_igual_ao_autovetor():
    e = pose.elipse_equivalente(_retangulo((500, 260), (200, 60), -35))
    J = np.array([[e.mu20, e.mu11], [e.mu11, e.mu02]])
    lam, vec = np.linalg.eigh(J)
    q = vec[:, np.argmax(lam)]
    th = np.arctan2(q[1], q[0])
    th = th - np.pi if th > np.pi / 2 else (th + np.pi if th <= -np.pi / 2 else th)
    assert np.isclose(e.theta, th)
    assert np.isclose(e.a, np.sqrt(4 * lam.max() / e.m00))
    assert np.isclose(e.b, np.sqrt(4 * lam.min() / e.m00))


def test_eixo_vertical_fica_em_mais_90_graus():
    m = np.zeros((540, 960), np.uint8)
    m[100:300, 400:430] = 255            # comprido na direção de v
    th = pose.elipse_equivalente(m).theta
    assert np.isclose(th, np.pi / 2)     # (−π/2, π/2]: nunca −π/2


def test_translacao_so_muda_o_centroide():
    m = _retangulo((300, 200), (150, 40), 40)
    t = np.roll(np.roll(m, 120, axis=1), 80, axis=0)
    e1, e2 = pose.elipse_equivalente(m), pose.elipse_equivalente(t)
    assert np.isclose(e2.u - e1.u, 120) and np.isclose(e2.v - e1.v, 80)
    for campo in ("m00", "mu20", "mu02", "mu11", "a", "b", "theta"):
        assert np.isclose(getattr(e1, campo), getattr(e2, campo))


def test_circulo_tem_orientacao_nao_confiavel():
    e = pose.elipse_equivalente(_elipse((480, 270), (60, 60), 0))
    assert np.isclose(e.rho, 1.0, atol=0.02)
    assert not e.orientacao_confiavel
    assert pose.elipse_equivalente(_retangulo((480, 270), (120, 50), 10)).orientacao_confiavel


def test_pose_imagem_leva_centroide_para_3840x2160():
    m = _retangulo((600.0, 220.0), (120, 50), 30)
    e = pose.elipse_equivalente(m)
    uc, vc, th = pose.pose_imagem(m, escala=0.25)
    u0, v0 = para_original(e.u, e.v, 0.25)
    assert np.isclose(uc, u0) and np.isclose(vc, v0)
    assert np.isclose(th, e.theta)
    assert 2390 < uc < 2420 and 870 < vc < 900   # ≈ (600·4, 220·4)


def test_mascara_vazia_ou_3d_falha():
    with pytest.raises(ValueError):
        pose.elipse_equivalente(np.zeros((540, 960), np.uint8))
    with pytest.raises(ValueError):
        pose.elipse_equivalente(np.zeros((540, 960, 3), np.uint8))


# --------------------------------------------------------------------------
# Sobreposição
# --------------------------------------------------------------------------

def test_overlay_nao_altera_entrada_e_desenha():
    quadro = np.full((540, 960, 3), 40, np.uint8)
    m = _retangulo((480, 270), (200, 60), 30)
    antes = quadro.copy()
    saida = desenhar_overlay(quadro, m, pose=pose.pose_imagem(m), k=7)
    assert np.array_equal(quadro, antes)
    assert saida.shape == quadro.shape
    assert (saida != quadro).any(axis=2).sum() > 1000


def test_overlay_centroide_cai_no_lugar_certo_no_quadro_original():
    m = _retangulo((600, 220), (120, 50), 30)
    e = pose.elipse_equivalente(m)
    grande = np.zeros((2160, 3840, 3), np.uint8)
    saida = desenhar_overlay(grande, m, e)
    uc, vc, _ = pose.pose_imagem(m, escala=0.25)
    # o eixo principal (vermelho) passa pelo centroide no quadro 4K
    u, v = int(round(uc)), int(round(vc))
    janela = saida[v - 3:v + 4, u - 3:u + 4]
    assert (janela[..., 2] > 200).any()


def test_overlay_sem_deteccao():
    quadro = np.zeros((540, 960, 3), np.uint8)
    saida = desenhar_overlay(quadro, None, k=3)
    assert saida.shape == quadro.shape and saida.any()
