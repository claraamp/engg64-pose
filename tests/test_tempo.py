import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import avaliacao  # noqa: E402
import io_csv  # noqa: E402
import main  # noqa: E402
from convencoes import fps_medido  # noqa: E402

N_QUADROS, FPS = 12, 10.0


def test_fps_medido():
    # 675 quadros a 30000/1001: o último fica em 674 · 1001/30 ms
    assert fps_medido(675, 0.0, 674 * 1001 / 30, 29.992) == pytest.approx(30000 / 1001)
    # vídeo que não começa em 0 ms: só o intervalo importa
    assert fps_medido(675, 500.0, 500.0 + 674 * 1001 / 30, 29.992) == pytest.approx(30000 / 1001)
    # com 1 quadro não há intervalo: usa o valor de reserva
    assert fps_medido(1, 0.0, 0.0, 29.992) == 29.992
    assert fps_medido(0, 0.0, 0.0, 29.992) == 29.992


@pytest.fixture
def video_sintetico(tmp_path):
    caminho = str(tmp_path / "sintetico.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (64, 48))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    for _ in range(N_QUADROS):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    return caminho


def test_processar_usa_fps_medido(video_sintetico, tmp_path, monkeypatch):
    # A segmentação ainda não existe: todo quadro sai inválido.
    monkeypatch.setattr(main.segmentacao, "reduzir", lambda q, e: q)
    monkeypatch.setattr(main.segmentacao, "segmentar", lambda q: q[..., 0])
    monkeypatch.setattr(main.segmentacao, "limpar_e_listar", lambda m: (m, None, None))
    monkeypatch.setattr(main.segmentacao, "selecionar_marcador", lambda m, e, listados=None: (None, e))
    # CAP_PROP_FPS errado de propósito, como no video1: o t_s não pode depender dele.
    # Embrulha o VideoCapture em vez de fazer subclasse de um tipo do OpenCV.
    abrir_original = cv2.VideoCapture

    class CapturaComFpsErrado:
        def __init__(self, caminho):
            self._cap = abrir_original(caminho)

        def get(self, prop):
            return 99.0 if prop == cv2.CAP_PROP_FPS else self._cap.get(prop)

        def __getattr__(self, nome):
            return getattr(self._cap, nome)

    monkeypatch.setattr(main.cv2, "VideoCapture", CapturaComFpsErrado)
    monkeypatch.chdir(tmp_path)  # o CSV vai para results/ dentro de tmp_path

    df = main.processar(video_sintetico, np.eye(3))

    assert len(df) == N_QUADROS
    assert (df["valido"] == 0).all()
    assert df["t_s"].to_numpy() == pytest.approx(np.arange(N_QUADROS) / FPS, abs=1e-6)
    io_csv.carregar(os.path.join("results", "sintetico_pose.csv"))
    tempos = avaliacao.carregar_tempos(os.path.join("results", "sintetico_tempos.csv"))
    assert list(tempos["k"]) == list(range(N_QUADROS)) and (tempos["tempo_s"] > 0).all()
