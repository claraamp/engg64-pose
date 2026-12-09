"""Ambiguidade de 180° em ψ: lacunas longas, --psi-inicial, unwrap e métricas."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import avaliacao  # noqa: E402
import graficos  # noqa: E402
import main  # noqa: E402
import pose  # noqa: E402


def _dif_graus(a, b):
    return np.degrees(np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))))


# --- dividir_trechos ------------------------------------------------------------

def test_dividir_trechos_mesma_regra_da_orientar():
    k = np.arange(100)
    valido = np.ones(100, bool)
    valido[30:40] = False          # 10 inválidos: mesmo trecho
    valido[60:80] = False          # 20 inválidos: separa
    trechos = pose.dividir_trechos(k, valido)
    assert [(t[0], t[-1]) for t in trechos] == [(0, 59), (80, 99)]
    assert pose.dividir_trechos(k, np.zeros(100, bool)) == []


# --- processar(): robô que dá meia-volta durante uma lacuna longa ---------------

ANTES, LACUNA, DEPOIS = 30, 20, 30     # 20 inválidos > LACUNA_MAX_QUADROS


@pytest.fixture
def video_meia_volta(tmp_path):
    """Retângulo andando para a direita (+u), some 20 quadros e volta andando
    para a esquerda: na lacuna o robô deu meia-volta, mas o eixo na imagem é o
    mesmo, então a continuidade sozinha manteria a frente antiga."""
    caminho = str(tmp_path / "meia_volta.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    for k in range(ANTES + LACUNA + DEPOIS):
        q = np.zeros((48, 64, 3), np.uint8)
        if k < ANTES:
            q[20:28, 10 + k:22 + k] = 255
        elif k >= ANTES + LACUNA:
            x = 45 - (k - ANTES - LACUNA)
            q[20:28, x:x + 12] = 255
        w.write(q)
    w.release()
    return caminho


@pytest.fixture
def H_20mm():
    # +u = −YW e −v = +XW, como a H_L, com 20 mm por pixel
    return np.array([[0, -1 / 20, 32], [-1 / 20, 0, 24], [0, 0, 1]])


@pytest.fixture
def pipeline_falso(monkeypatch, tmp_path):
    pose_imagem = main.pose.pose_imagem
    monkeypatch.setattr(main.pose, "pose_imagem", lambda m: pose_imagem(m, 1.0))
    monkeypatch.setattr(main.segmentacao, "reduzir", lambda q, e: q)
    monkeypatch.setattr(main.segmentacao, "segmentar", lambda q: (q[..., 0] > 128).astype(np.uint8) * 255)
    monkeypatch.setattr(main.segmentacao, "limpar_e_listar", lambda m: (m, None, None))
    monkeypatch.setattr(main.segmentacao, "selecionar_marcador",
                        lambda m, e, listados=None: (m if m.any() else None, e))
    monkeypatch.setattr(main, "caminho_csv", lambda v: str(tmp_path / f"{v}_pose.csv"))


DIREITA, ESQUERDA = -np.pi / 2, np.pi / 2   # +u = −YW


def _confere_meia_volta(df):
    antes = df[(df["k"] < ANTES) & (df["valido"] == 1)]
    depois = df[(df["k"] >= ANTES + LACUNA) & (df["valido"] == 1)]
    assert len(antes) == ANTES and len(depois) == DEPOIS
    assert np.all(_dif_graus(antes["psi_rad"], DIREITA) < 1e-6)
    assert np.all(_dif_graus(depois["psi_rad"], ESQUERDA) < 1e-6)


def test_meia_volta_na_lacuna_sem_psi_inicial(video_meia_volta, pipeline_falso, H_20mm):
    _confere_meia_volta(main.processar(video_meia_volta, H_20mm))


def test_meia_volta_na_lacuna_com_psi_inicial(video_meia_volta, pipeline_falso, H_20mm):
    # antes: o --psi-inicial desligava o movimento e o 2º trecho saía de ré
    _confere_meia_volta(main.processar(video_meia_volta, H_20mm, psi_inicial=DIREITA))


def test_psi_inicial_continua_mandando_no_1o_trecho(video_meia_volta, pipeline_falso, H_20mm):
    df = main.processar(video_meia_volta, H_20mm, psi_inicial=ESQUERDA)   # contra o movimento, de propósito
    antes = df[(df["k"] < ANTES) & (df["valido"] == 1)]
    assert np.all(_dif_graus(antes["psi_rad"], ESQUERDA) < 1e-6)


# --- pose.frente_por_trecho(): trecho parado depois de uma lacuna -------------

def test_trecho_parado_herda_a_correcao_do_anterior():
    # 1º trecho anda em +XW com ψ invertido (a votação vira); depois de uma
    # lacuna, o robô fica parado com o ψ que a continuidade deu (o mesmo ψ
    # invertido): ele tem que virar junto
    k = np.arange(100)
    X = np.where(k < 40, 11.0 * k, 500.0)
    Y = np.zeros(100)
    psi = np.full(100, np.pi)                 # frente certa é 0
    for a in (X, Y, psi):
        a[40:60] = np.nan
    novo, trechos = pose.frente_por_trecho(k, X, Y, psi)
    assert [t["fonte"] for t in trechos] == ["movimento", "continuidade"]
    assert np.isnan(novo[40:60]).all()
    validos = np.isfinite(novo)
    assert np.all(_dif_graus(novo[validos], 0.0) < 1e-9)


def test_psi_inicial_dado_nao_deixa_votar_no_1o_trecho():
    k = np.arange(40)
    X, Y, psi = 11.0 * k, np.zeros(40), np.full(40, np.pi)    # anda em +XW, ψ contra
    novo, trechos = pose.frente_por_trecho(k, X, Y, psi, psi_inicial_dado=True)
    assert trechos[0]["fonte"] == "psi_inicial" and np.allclose(novo, psi)


def test_frente_por_trecho_sem_validos():
    nan = np.full(5, np.nan)
    novo, trechos = pose.frente_por_trecho(np.arange(5), nan, nan, nan)
    assert np.isnan(novo).all() and trechos == []


def test_resumo_trechos():
    assert main.resumo_trechos([]) == "nenhum trecho válido"
    assert main.resumo_trechos([{"fonte": "movimento"}]) == "1 trecho (movimento: 1)"
    t = [{"fonte": "psi_inicial"}, {"fonte": "movimento"}, {"fonte": "movimento"}]
    assert main.resumo_trechos(t) == "3 trechos (psi_inicial: 1, movimento: 2)"


# --- graficos.psi_continuo_graus ------------------------------------------------

def _df(k, psi):
    psi = np.asarray(psi, dtype=float)
    return pd.DataFrame({"k": k, "valido": np.isfinite(psi).astype(int), "psi_rad": psi})


def test_unwrap_tira_o_salto_de_360_e_respeita_a_lacuna():
    k = np.arange(80)
    graus = np.linspace(170, 200, 80)                 # cruza ±180°
    psi = np.radians(graus)
    psi = np.angle(np.exp(1j * psi))
    psi[30:50] = np.nan                               # lacuna longa
    out = graficos.psi_continuo_graus(_df(k, psi))
    assert len(out) == 80 and np.isnan(out[30:50]).all()
    ok = ~np.isnan(out)
    assert np.allclose(out[ok], graus[ok], atol=1e-9)  # sem pular 360° nem dentro nem entre trechos


def test_unwrap_sem_validos():
    assert np.isnan(graficos.psi_continuo_graus(_df(np.arange(3), [np.nan] * 3))).all()


# --- avaliacao.saltos_psi / erro_psi --------------------------------------------

def test_saltos_psi_acha_a_frente_trocada_so_dentro_do_trecho():
    k = np.arange(100)
    psi = np.full(100, 0.1)
    psi[20:25] = 0.1 + np.pi                          # 5 quadros com a frente trocada
    psi[40:60] = np.nan                               # lacuna longa
    psi[60:] = 2.0                                    # girou na lacuna: não conta
    s = avaliacao.saltos_psi(_df(k, np.angle(np.exp(1j * psi))))
    assert list(zip(s["k_antes"], s["k"])) == [(19, 20), (24, 25)]
    assert np.allclose(np.abs(s["dpsi_graus"]), 180.0)


def test_saltos_psi_passagem_por_180_nao_e_salto():
    psi = np.angle(np.exp(1j * np.radians(np.linspace(170, 190, 20))))
    assert avaliacao.saltos_psi(_df(np.arange(20), psi)).empty


def test_erro_psi_contra_gt():
    df = _df(np.arange(10), np.radians([10, 20, 30, 40, 50, 60, 70, 80, 90, np.nan]))
    gt = pd.DataFrame({"k": [0, 3, 6, 9, 12], "visivel": [1, 1, 1, 1, 0],
                       "psi_rad": np.radians([12, 40, 60 - 180, 0, 0])})
    r = avaliacao.erro_psi(df, gt)
    assert r["n"] == 3                                # k = 9 inválido no pipeline, 12 invisível
    assert r["n_frente_trocada"] == 1
    assert r["max_graus"] == pytest.approx(170.0)
    assert r["mediana_graus"] == pytest.approx(2.0)


def test_erro_psi_sem_quadros_em_comum():
    r = avaliacao.erro_psi(_df([0], [0.0]), pd.DataFrame({"k": [5], "visivel": [1], "psi_rad": [0.0]}))
    assert r["n"] == 0 and r["n_frente_trocada"] == 0
