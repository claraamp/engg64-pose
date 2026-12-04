import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import inspecionar_videos as iv  # noqa: E402

N_QUADROS, FPS, LARGURA, ALTURA = 12, 10.0, 64, 48


@pytest.fixture
def video_sintetico(tmp_path):
    """Vídeo pequeno com N_QUADROS quadros; o quadro k tem brilho 20·k."""
    caminho = str(tmp_path / "sintetico.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (LARGURA, ALTURA))
    if not w.isOpened():
        pytest.skip("OpenCV sem codec MJPG para escrever o vídeo de teste")
    for k in range(N_QUADROS):
        w.write(np.full((ALTURA, LARGURA, 3), 20 * k, np.uint8))
    w.release()
    return caminho


def test_inspecionar_conta_quadros_lidos(video_sintetico):
    m = iv.inspecionar(video_sintetico, LARGURA, ALTURA)
    assert m["video"] == "sintetico"
    assert (m["largura_px"], m["altura_px"]) == (LARGURA, ALTURA)
    assert m["n_quadros"] == N_QUADROS
    assert m["fps_medido"] == pytest.approx(FPS, rel=1e-3)
    assert m["duracao_s"] == pytest.approx(N_QUADROS / FPS, rel=1e-3)
    assert m["quadros_ocultos"] == 0  # o AVI em MJPG não tem lista de edição
    assert set(m) == set(iv.COLUNAS_METADADOS)


def test_inspecionar_falha_com_resolucao_errada(video_sintetico):
    # o padrão é 3840 × 2160; o vídeo de teste tem 64 × 48
    with pytest.raises(ValueError, match="64 × 48"):
        iv.inspecionar(video_sintetico)


def test_amostra_avisa_quando_o_video_acaba(video_sintetico, tmp_path):
    with pytest.warns(UserWarning, match=r"\[50\]"):
        salvos = iv.salvar_amostras(video_sintetico, [0, 50], str(tmp_path / "amostras"))
    assert len(salvos) == 1


def test_amostra_falha_se_video_nao_abre(tmp_path):
    with pytest.raises(FileNotFoundError):
        iv.salvar_amostras(str(tmp_path / "nao_existe.mp4"), [0], str(tmp_path / "amostras"))


def test_indices_amostra():
    assert iv.indices_amostra(675, 3) == [0, 337, 674]
    assert iv.indices_amostra(2, 5) == [0, 1]
    assert iv.indices_amostra(0, 3) == []


def test_amostra_salva_o_quadro_k_certo(video_sintetico, tmp_path):
    salvos = iv.salvar_amostras(video_sintetico, [0, 5, 11], str(tmp_path / "amostras"))
    assert [os.path.basename(s) for s in salvos] == [
        "sintetico_k0000.jpg", "sintetico_k0005.jpg", "sintetico_k0011.jpg"]
    brilho = [cv2.imread(s).mean() for s in salvos]
    assert brilho == pytest.approx([0, 100, 220], abs=6)  # tolerância da compressão JPEG


def test_listar_videos_ignora_maiusculas(tmp_path):
    for nome in ["b.MP4", "a.mp4", "H.txt", ".gitkeep"]:
        (tmp_path / nome).touch()
    assert [os.path.basename(v) for v in iv.listar_videos(str(tmp_path))] == ["a.mp4", "b.MP4"]
