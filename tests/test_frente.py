"""Frente do robô pelo sentido do movimento (pose.orientar_pelo_movimento)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import main  # noqa: E402
import pose  # noqa: E402


def _reta(n=60, rumo_graus=30.0, mm_por_quadro=11.0, invertido=False):
    """Robô andando em linha reta na direção `rumo`; ψ com ou sem os 180°."""
    a = np.radians(rumo_graus)
    k = np.arange(n)
    X, Y = 100 + mm_por_quadro * k * np.cos(a), -50 + mm_por_quadro * k * np.sin(a)
    psi = np.full(n, a + (np.pi if invertido else 0.0))
    return k, X, Y, np.angle(np.exp(1j * psi))


def _dif_graus(a, b):
    return np.degrees(np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))))


def test_frente_certa_nao_muda():
    k, X, Y, psi = _reta()
    novo, trechos = pose.orientar_pelo_movimento(k, X, Y, psi)
    assert np.allclose(novo, psi)
    assert trechos == [{"k_inicio": 0, "k_fim": 59, "invertido": False, "concordancia": 1.0}]


def test_frente_invertida_e_corrigida():
    k, X, Y, psi = _reta(invertido=True)
    novo, trechos = pose.orientar_pelo_movimento(k, X, Y, psi)
    assert np.all(_dif_graus(novo, np.radians(30)) < 1e-9)
    assert trechos[0]["invertido"] is True and trechos[0]["concordancia"] == 1.0
    assert np.all((novo > -np.pi) & (novo <= np.pi))


def test_curva_com_giro_continua_certa():
    # gira 90° ao longo do trecho (ψ acompanha o rumo), começando invertido
    n = 90
    k = np.arange(n)
    rumo = np.radians(np.linspace(0, 90, n))
    X = np.cumsum(11 * np.cos(rumo))
    Y = np.cumsum(11 * np.sin(rumo))
    novo, _ = pose.orientar_pelo_movimento(k, X, Y, rumo + np.pi)
    assert np.all(_dif_graus(novo, rumo) < 1e-9)


def test_parado_nao_decide():
    k, X, Y, psi = _reta(mm_por_quadro=0.5, invertido=True)    # 7,5 mm em 15 quadros
    novo, trechos = pose.orientar_pelo_movimento(k, X, Y, psi)
    assert np.allclose(novo, psi)
    assert trechos[0]["invertido"] is None


def test_quadros_invalidos_ficam_nan_e_lacuna_separa_trechos():
    k, X, Y, psi = _reta(n=100, invertido=True)
    psi = psi.copy()
    psi[60:] = np.angle(np.exp(1j * (psi[60:] + np.pi)))     # depois da lacuna, já certo
    for arr in (X, Y, psi):
        arr[40:60] = np.nan                                   # 20 inválidos > LACUNA_MAX_QUADROS
    novo, trechos = pose.orientar_pelo_movimento(k, X, Y, psi)
    assert np.isnan(novo[40:60]).all()
    assert [(t["k_inicio"], t["k_fim"], t["invertido"]) for t in trechos] == [(0, 39, True), (60, 99, False)]
    validos = np.isfinite(novo)
    assert np.all(_dif_graus(novo[validos], np.radians(30)) < 1e-9)


def test_lacuna_curta_nao_separa():
    k, X, Y, psi = _reta(n=80, invertido=True)
    for arr in (X, Y, psi):
        arr[30:40] = np.nan                                   # 10 inválidos: mesmo trecho
    _, trechos = pose.orientar_pelo_movimento(k, X, Y, psi)
    assert len(trechos) == 1 and trechos[0]["invertido"] is True


def test_sem_quadros_validos():
    nan = np.full(5, np.nan)
    novo, trechos = pose.orientar_pelo_movimento(np.arange(5), nan, nan, nan)
    assert np.isnan(novo).all() and trechos == []


# --- no processar() -------------------------------------------------------------

N_QUADROS = 40


@pytest.fixture
def video_robo_andando(tmp_path):
    """Quadros 64×48 com um retângulo andando para a direita (+u) 1 px por quadro."""
    caminho = str(tmp_path / "andando.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    for k in range(N_QUADROS):
        q = np.zeros((48, 64, 3), np.uint8)
        q[20:28, 10 + k:22 + k] = 255
        w.write(q)
    w.release()
    return caminho


@pytest.fixture
def H_20mm():
    # +u = −YW e −v = +XW, como a H_L, mas com 20 mm por pixel (o retângulo
    # anda 300 mm em 15 quadros, acima do mínimo para decidir)
    return np.array([[0, -1 / 20, 32], [-1 / 20, 0, 24], [0, 0, 1]])


def _pipeline_falso(monkeypatch, tmp_path, psi_bruto=None):
    """Segmentação trivial (o retângulo branco), escala 1 e, se psi_bruto for
    dado, um pose_mundo que devolve sempre esse ψ (o lado "errado" ou "certo"
    da ambiguidade), para testar só a escolha da frente."""
    pose_imagem = main.pose.pose_imagem
    monkeypatch.setattr(main.pose, "pose_imagem", lambda m: pose_imagem(m, 1.0))
    monkeypatch.setattr(main.segmentacao, "reduzir", lambda q, e: q)
    monkeypatch.setattr(main.segmentacao, "segmentar", lambda q: (q[..., 0] > 128).astype(np.uint8) * 255)
    monkeypatch.setattr(main.segmentacao, "limpar_e_listar", lambda m: (m, None, None))
    monkeypatch.setattr(main.segmentacao, "selecionar_marcador", lambda m, e, listados=None: (m, e))
    monkeypatch.setattr(main, "caminho_csv", lambda v: str(tmp_path / f"{v}_pose.csv"))
    if psi_bruto is not None:
        def pose_mundo(uc, vc, thetaI, H):
            X, Y = pose.imagem_para_mundo([uc], [vc], H)
            return float(X[0]), float(Y[0]), psi_bruto
        monkeypatch.setattr(main.pose, "pose_mundo", pose_mundo)


@pytest.mark.parametrize("psi_bruto", [np.pi / 2, -np.pi / 2])
def test_processar_escolhe_a_frente_pelo_movimento(video_robo_andando, tmp_path, monkeypatch, H_20mm, psi_bruto):
    # andando para a direita na tela (+u = −YW), a frente é ψ = −90°,
    # venha o ψ bruto de um lado ou do outro da ambiguidade
    _pipeline_falso(monkeypatch, tmp_path, psi_bruto)
    df = main.processar(video_robo_andando, H_20mm)
    assert df["valido"].all()
    assert np.all(_dif_graus(df["psi_rad"], -np.pi / 2) < 1e-6)


def test_processar_com_o_pose_mundo_de_verdade(video_robo_andando, tmp_path, monkeypatch, H_20mm):
    _pipeline_falso(monkeypatch, tmp_path)
    df = main.processar(video_robo_andando, H_20mm)
    assert np.all(_dif_graus(df["psi_rad"], -np.pi / 2) < 1e-6)


def test_psi_inicial_manual_tem_prioridade(video_robo_andando, tmp_path, monkeypatch, H_20mm):
    _pipeline_falso(monkeypatch, tmp_path)
    df = main.processar(video_robo_andando, H_20mm, psi_inicial=np.pi / 2)   # contra o movimento, de propósito
    assert np.all(_dif_graus(df["psi_rad"], np.pi / 2) < 1e-6)
