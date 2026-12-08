import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import comparar_segmentacao as cs  # noqa: E402
import segmentacao  # noqa: E402

VERMELHO = (40, 40, 220)     # BGR, r − max(g, b) = 180
ROSADO = (110, 105, 178)     # cor típica da cruz, r − max(g, b) = 68


def _quadro():
    """Quadro 1920×1080 cinza com um marcador e uma "cruz" rosada dentro da JANELA_CRUZ."""
    q = np.full((1080, 1920, 3), 90, np.uint8)
    cv2.rectangle(q, (300, 300), (360, 340), VERMELHO, -1)
    cv2.rectangle(q, (940, 500), (980, 530), ROSADO, -1)
    return q


def test_regioes_referencia():
    ref = cs.regioes_referencia(_quadro())
    assert ref["marcador"][320, 330] and not ref["marcador"][300, 300]  # sem a borda
    assert ref["cruz"][515, 960] and not ref["cruz"][320, 330]
    assert not ref["fundo"][320, 330] and ref["fundo"][100, 100]


def test_regioes_referencia_sem_marcador():
    assert cs.regioes_referencia(np.full((1080, 1920, 3), 90, np.uint8)) is None


def test_medir_mascara():
    q = _quadro()
    ref = cs.regioes_referencia(q)
    r = cs.medir_mascara(segmentacao.segmentar(q, "diferenca"), ref)
    assert r["marcador_retido_pct"] == 100 and r["cruz_incluida_pct"] == 0
    assert r["fundo_px"] == 0 and r["n_espurios"] == 0

    # máscara com um ponto espúrio de 25 px longe do marcador
    m = segmentacao.segmentar(q, "diferenca")
    m[800:805, 1500:1505] = 255
    r = cs.medir_mascara(m, ref)
    assert r["n_espurios"] == 1 and r["maior_espurio_px"] == 25 and r["fundo_px"] == 25


def test_varrer_limiar():
    valores = {
        "marcador": np.array([[100, 0, 0], [120, 0, 0]]),
        "cruz": np.array([[60, 0, 0], [90, 0, 0]]),
        "fundo": np.array([[0, 0, 0]]),
    }
    v = cs.varrer_limiar(valores, n_quadros=1).set_index("limiar")
    assert v.loc[85, "marcador_retido_pct"] == 100 and v.loc[85, "cruz_incluida_pct"] == 50
    assert v.loc[110, "marcador_retido_pct"] == 50


def test_rho():
    m = np.zeros((200, 200), np.uint8)
    m[50:70, 50:110] = 1                      # retângulo 60 × 20: ρ = 3
    assert abs(cs._rho(m) - 3) < 0.01
    m[:] = 0
    cv2.circle(m, (100, 100), 40, 1, -1)
    assert abs(cs._rho(m) - 1) < 0.01


def test_conferir_quadro():
    q = _quadro()
    r = cs.conferir_quadro(q)
    assert r["maior_e_marcador"] and r["area_marcador_px"] == 61 * 41
    assert r["cruz_px"] == 0 and r["n_espurios"] == 0

    # vermelho na janela da cruz e um espúrio de 25 px longe do marcador
    q[515:518, 960:962] = VERMELHO
    q[800:805, 1500:1505] = VERMELHO
    r = cs.conferir_quadro(q)
    assert r["cruz_px"] == 6 and r["n_espurios"] == 1 and r["maior_espurio_px"] == 25

    assert r["falha"] == ""

    # sem marcador: o quadro conta como falha em vez de sumir
    r = cs.conferir_quadro(np.full((1080, 1920, 3), 90, np.uint8))
    assert r["falha"] == "sem_referencia" and not r["maior_e_marcador"] and r["area_marcador_px"] == 0


def test_tabela_conferencia_conta_falhas():
    import pandas as pd
    ok = {"video": "v", "k": 0, **cs.conferir_quadro(_quadro())}
    falha = {"video": "v", "k": 1, **cs._falha("mascara_vazia")}
    linha = cs.tabela_conferencia(pd.DataFrame([ok, falha], columns=cs.COLUNAS_CONFERENCIA)).splitlines()[2]
    assert linha.startswith("| v | 2 | 1 | 1 | 2501 a 2501 |")
