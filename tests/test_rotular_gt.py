"""Ground truth manual: amostra, rótulo a partir das pontas, formato e anotador."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import cv2  # noqa: E402

import rotular_gt as gt  # noqa: E402
from convencoes import ALTURA_ORIGINAL, LARGURA_ORIGINAL  # noqa: E402

H = np.loadtxt(os.path.join(os.path.dirname(__file__), "..", "data", "H.txt"))


# --- amostra -----------------------------------------------------------------

def test_amostra_dos_dois_videos():
    v1 = gt.amostra_k("video1", 675)
    v2 = gt.amostra_k("video2", 360)
    sist1 = [k for k, o in v1 if o == gt.ORIGEM_SISTEMATICA]
    sist2 = [k for k, o in v2 if o == gt.ORIGEM_SISTEMATICA]
    assert sist1 == list(range(15, 675, 30)) and len(sist1) == 22
    assert sist2 == list(range(15, 360, 30)) and len(sist2) == 12
    assert [k for k, o in v1 if o == gt.ORIGEM_DIFICIL] == [0]
    assert [k for k, o in v2 if o == gt.ORIGEM_DIFICIL] == [0, 359]


def test_amostra_sistematica_fora_dos_quadros_de_ajuste():
    # ESCALA e LIMIAR_VERMELHO foram escolhidos com k múltiplo de 10
    for video, n in (("video1", 675), ("video2", 360)):
        assert all(k % 10 != 0 for k, o in gt.amostra_k(video, n) if o == gt.ORIGEM_SISTEMATICA)


# --- rótulo a partir das pontas ------------------------------------------------

def test_frente_para_a_direita():
    r = gt.rotulo_de_pontos((2100, 1000), (1980, 1000), H)
    assert (r["uc_px"], r["vc_px"]) == (2040, 1000)
    assert np.isclose(r["thetaI_rad"], 0)
    # +u é −YW: frente para a direita na tela = ψ ≈ −90°
    assert np.isclose(np.degrees(r["psi_rad"]), -90, atol=0.5)


def test_frente_para_cima_e_para_baixo():
    cima = gt.rotulo_de_pontos((2000, 900), (2000, 1020), H)
    baixo = gt.rotulo_de_pontos((2000, 1020), (2000, 900), H)
    # o eixo é o mesmo (θI = π/2, no intervalo (−π/2, π/2]); ψ difere de 180°
    assert np.isclose(cima["thetaI_rad"], np.pi / 2) and np.isclose(baixo["thetaI_rad"], np.pi / 2)
    assert np.isclose(cima["psi_rad"], 0, atol=1e-9)              # −v = +XW
    assert np.isclose(abs(baixo["psi_rad"]), np.pi, atol=1e-9)


@pytest.mark.parametrize("graus", [-170, -100, -45, 0, 30, 89, 135])
def test_psi_bate_com_a_relacao_das_convencoes(graus):
    # ψ ≈ −90° − (direção na imagem), com até 0,42° pela anisotropia da H_L
    a = np.radians(graus)
    c = np.array([1900.0, 1100.0])
    r = gt.rotulo_de_pontos(c + 60 * np.array([np.cos(a), np.sin(a)]),
                            c - 60 * np.array([np.cos(a), np.sin(a)]), H)
    dif = np.angle(np.exp(1j * (r["psi_rad"] - (-np.pi / 2 - a))))
    assert abs(np.degrees(dif)) < 0.5
    assert -np.pi / 2 < r["thetaI_rad"] <= np.pi / 2


def test_pontas_coincidentes():
    with pytest.raises(ValueError):
        gt.rotulo_de_pontos((100, 100), (102, 101), H)


# --- formato ---------------------------------------------------------------------

def _linhas():
    return [gt.linha_gt("video1", 675, 45, gt.ORIGEM_SISTEMATICA,
                        gt.rotulo_de_pontos((2100, 1000), (1980, 1010), H)),
            gt.linha_gt("video1", 675, 15, gt.ORIGEM_SISTEMATICA, None)]


def test_salvar_e_carregar(tmp_path):
    caminho = tmp_path / "video1_gt.csv"
    gt.salvar_gt(_linhas(), str(caminho))
    df = gt.carregar_gt(str(caminho))
    assert list(df["k"]) == [15, 45]                       # ordenado por k
    assert df.loc[0, gt.COLUNAS_ROTULO].isna().all()       # não visível: vazio, nunca 0
    assert np.isclose(df.loc[1, "uc_px"], 2040)


def test_validar_rejeita_formato_errado():
    df = pd.DataFrame(_linhas(), columns=gt.COLUNAS_GT)
    with pytest.raises(ValueError):
        gt.validar_gt(pd.concat([df, df.iloc[[0]]]))       # k repetido
    errado = df.copy()
    errado.loc[1, "uc_px"] = 0.0                           # visivel = 0 com valor
    with pytest.raises(ValueError):
        gt.validar_gt(errado)
    errado = df.copy()
    errado.loc[0, "psi_rad"] = np.nan                      # visivel = 1 com buraco
    with pytest.raises(ValueError):
        gt.validar_gt(errado)


# --- coordenadas da janela ------------------------------------------------------

def test_tela_e_original_ida_e_volta():
    for fator, origem in ((1 / 3, (0, 0)), (3, (1700, 900))):
        u, v = gt.tela_para_original(123.4, 56.7, fator, origem)
        x, y = gt.original_para_tela(u, v, fator, origem)
        assert np.isclose(x, 123.4) and np.isclose(y, 56.7)


def test_centro_de_pixel_no_zoom():
    # zoom 3 sem interpolação: os pixels 0–2 da tela são o pixel 0 do recorte,
    # e o do meio (1) cai no centro dele
    assert gt.tela_para_original(1, 1, 3, (100, 200)) == (100.0, 200.0)


def test_origem_zoom_fica_dentro_do_quadro():
    assert gt.origem_zoom(5, 5) == (0, 0)
    assert gt.origem_zoom(3839, 2159) == (LARGURA_ORIGINAL - gt.LADO_ZOOM, ALTURA_ORIGINAL - gt.LADO_ZOOM)
    assert gt.origem_zoom(2000, 1000) == (2000 - gt.LADO_ZOOM // 2, 1000 - gt.LADO_ZOOM // 2)


# --- anotador e laço com janela falsa ----------------------------------------------

def _quadro_com_marcador(centro=(2000, 1000), tamanho=(130, 70), graus=20):
    q = np.full((ALTURA_ORIGINAL, LARGURA_ORIGINAL, 3), 90, np.uint8)
    caixa = np.round(cv2.boxPoints((centro, tamanho, graus))).astype(np.int32)
    cv2.fillPoly(q, [caixa], (30, 30, 220))
    return q


def _cliques_para(frente, tras, largura_visao=gt.LARGURA_VISAO):
    """Eventos que uma pessoa geraria: um clique na visão geral perto do
    marcador e depois as duas pontas no zoom (coordenadas da janela)."""
    f = largura_visao / LARGURA_ORIGINAL
    c = ((frente[0] + tras[0]) / 2 + 20, (frente[1] + tras[1]) / 2 - 15)   # perto, não em cima
    geral = gt.original_para_tela(*c, f)
    origem = gt.origem_zoom(*c)
    return [geral, gt.original_para_tela(*frente, gt.ZOOM, origem),
            gt.original_para_tela(*tras, gt.ZOOM, origem)]


class JanelaFalsa:
    """Entrega um roteiro de eventos por quadro: listas de (cliques, tecla)."""

    def __init__(self, roteiros):
        self.roteiros = list(roteiros)
        self.atual = []
        self.quadros_mostrados = 0
        self.imagens = []
        self.titulos = []

    def mostrar(self, img, deslocamento_y=0):
        self.imagens.append(img.shape)

    def ocioso(self):
        return True

    def eventos(self):
        if not self.atual:
            if not self.roteiros:
                raise AssertionError("pediu rótulo de um quadro a mais")
            self.atual = list(self.roteiros.pop(0))
            self.quadros_mostrados += 1
        return self.atual.pop(0)


def test_anotador_recupera_as_pontas():
    frente, tras = (2061.0, 1022.0), (1939.0, 978.0)
    an = gt.Anotador(_quadro_com_marcador())
    g, f, t = _cliques_para(frente, tras)
    an.clique(*g)
    assert an.estado == "zoom"
    an.clique(*f)
    an.clique(*t)
    assert an.estado == "confirmar"
    assert np.allclose(an.pontos, [frente, tras], atol=1e-9)
    assert an.imagem().shape[:2] == (gt.LADO_ZOOM * gt.ZOOM + 28, gt.LADO_ZOOM * gt.ZOOM)
    assert an.tecla(13) == "aceitar"


def test_anotador_teclas():
    an = gt.Anotador(_quadro_com_marcador())
    assert an.tecla(13) is None                 # Enter sem as duas pontas não aceita
    g, f, t = _cliques_para((2061, 1022), (1939, 978))
    an.clique(*g)
    an.clique(*f)
    an.tecla(ord("r"))
    assert an.pontos == [] and an.estado == "zoom"
    an.tecla(gt.TECLA_ESC)
    assert an.estado == "geral" and an.origem is None
    assert an.tecla(ord("n")) == "nao_visivel"
    assert an.tecla(ord("p")) == "pular"
    assert an.tecla(ord("q")) == "sair"


def test_anotador_ignora_clique_duplo():
    an = gt.Anotador(_quadro_com_marcador())
    g, f, _ = _cliques_para((2061, 1022), (1939, 978))
    an.clique(*g)
    an.clique(*f)
    an.clique(*f)
    assert an.pontos == [] and an.estado == "zoom"


def test_anotador_recusa_quadro_reduzido():
    with pytest.raises(ValueError):
        gt.Anotador(np.zeros((1080, 1920, 3), np.uint8))


@pytest.fixture
def video_4k(tmp_path):
    """4 quadros 3840×2160 com o marcador andando 40 px por quadro."""
    caminho = str(tmp_path / "video9.avi")
    w = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"MJPG"), 10, (LARGURA_ORIGINAL, ALTURA_ORIGINAL))
    centros = [(1800 + 40 * k, 1000) for k in range(4)]
    for c in centros:
        w.write(_quadro_com_marcador(c, graus=0))
    w.release()
    return caminho, centros


def test_rotular_video_grava_retoma_e_refaz(tmp_path, video_4k):
    caminho, centros = video_4k
    amostra = {"passo": 2, "deslocamento": 1, "casos_dificeis": {}}   # quadros 1 e 3
    pasta = str(tmp_path / "gt")
    ponta = lambda c, s: (c[0] + s * 65, c[1])          # noqa: E731  (frente para a direita)
    ev1 = _cliques_para(ponta(centros[1], 1), ponta(centros[1], -1))
    roteiro_k1 = [([ev1[0]], None), ([ev1[1]], None), ([ev1[2]], None), ([], 13)]
    roteiro_k3 = [([], ord("n"))]
    janela = JanelaFalsa([roteiro_k1, roteiro_k3])
    df = gt.rotular_video(caminho, H, janela=janela, pasta=pasta, amostra=amostra)
    assert janela.quadros_mostrados == 2
    assert list(df["k"]) == [1, 3] and list(df["visivel"]) == [1, 0]
    assert np.isclose(df.loc[0, "uc_px"], centros[1][0]) and np.isclose(df.loc[0, "vc_px"], centros[1][1])
    assert np.isclose(np.degrees(df.loc[0, "psi_rad"]), -90, atol=0.5)
    assert os.path.exists(gt.caminho_gt("video9", pasta))

    # retomar: nada a pedir (a janela falsa sem roteiro falharia se pedisse)
    df2 = gt.rotular_video(caminho, H, janela=JanelaFalsa([]), pasta=pasta, amostra=amostra)
    pd.testing.assert_frame_equal(df, df2)

    # refazer o 3, agora visível
    ev3 = _cliques_para(ponta(centros[3], 1), ponta(centros[3], -1))
    roteiro = [([ev3[0]], None), ([ev3[1]], None), ([ev3[2]], None), ([], 32)]
    df3 = gt.rotular_video(caminho, H, janela=JanelaFalsa([roteiro]), refazer=[3], pasta=pasta,
                           amostra=amostra)
    assert list(df3["visivel"]) == [1, 1]
    assert np.isclose(df3.loc[1, "uc_px"], centros[3][0])


def test_sair_no_meio_guarda_o_que_foi_feito(tmp_path, video_4k):
    caminho, centros = video_4k
    amostra = {"passo": 2, "deslocamento": 1, "casos_dificeis": {}}
    pasta = str(tmp_path / "gt")
    janela = JanelaFalsa([[([], ord("n"))], [([], ord("q"))]])
    df = gt.rotular_video(caminho, H, janela=janela, pasta=pasta, amostra=amostra)
    assert list(df["k"]) == [1]
    assert list(gt.carregar_gt(gt.caminho_gt("video9", pasta))["k"]) == [1]


def test_folha_de_revisao(tmp_path, video_4k):
    caminho, centros = video_4k
    linhas = [gt.linha_gt("video9", 4, 1, gt.ORIGEM_SISTEMATICA,
                          gt.rotulo_de_pontos((centros[1][0] + 65, 1000), (centros[1][0] - 65, 1000), H)),
              gt.linha_gt("video9", 4, 3, gt.ORIGEM_SISTEMATICA, None)]
    df = gt.salvar_gt(linhas, str(tmp_path / "video9_gt.csv"))
    folha = gt.folha_revisao(caminho, df, colunas=2)
    assert folha.shape == (gt.LADO_REVISAO, 2 * gt.LADO_REVISAO, 3)


# --- gravação segura ---------------------------------------------------------------

def test_gravacao_tenta_de_novo_se_o_arquivo_estiver_travado(tmp_path, monkeypatch):
    caminho = str(tmp_path / "video1_gt.csv")
    real = os.replace
    falhas = {"n": 2}

    def replace_travado(a, b):
        if falhas["n"]:
            falhas["n"] -= 1
            raise PermissionError("travado pelo OneDrive")
        return real(a, b)

    monkeypatch.setattr(gt.os, "replace", replace_travado)
    monkeypatch.setattr(gt, "ESPERA_GRAVAR_S", 0)
    monkeypatch.setattr(gt.time, "sleep", lambda s: None)
    gt.salvar_gt(_linhas(), caminho)
    assert list(gt.carregar_gt(caminho)["k"]) == [15, 45]
    assert not any(n.endswith(".tmp") for n in os.listdir(tmp_path))


def test_gravacao_travada_nao_estraga_o_arquivo_anterior(tmp_path, monkeypatch):
    caminho = str(tmp_path / "video1_gt.csv")
    gt.salvar_gt(_linhas()[:1], caminho)
    antes = open(caminho, encoding="utf-8").read()

    def sempre_travado(a, b):
        raise PermissionError("travado")

    monkeypatch.setattr(gt.os, "replace", sempre_travado)
    monkeypatch.setattr(gt.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError, match="tmp"):
        gt.salvar_gt(_linhas(), caminho)
    assert open(caminho, encoding="utf-8").read() == antes    # o anterior continua inteiro


# --- validação, recálculo e vídeo certo -------------------------------------------------

def test_validar_pega_clique_fora_da_imagem_e_centroide_editado():
    df = pd.DataFrame(_linhas(), columns=gt.COLUNAS_GT)
    fora = df.copy()
    fora.loc[0, "u_frente_px"] = 3900.0
    with pytest.raises(ValueError, match="fora da imagem"):
        gt.validar_gt(fora)
    editado = df.copy()
    editado.loc[0, "uc_px"] += 5
    with pytest.raises(ValueError, match="ponto médio"):
        gt.validar_gt(editado)
    k_fora = df.copy()
    k_fora.loc[0, "k"] = 675
    with pytest.raises(ValueError, match="fora do vídeo"):
        gt.validar_gt(k_fora)


def test_recalcular_com_outra_H_mantem_os_cliques():
    df = pd.DataFrame(_linhas(), columns=gt.COLUNAS_GT)
    H2 = H.copy()
    H2[0, 2] += 100                                  # origem do mundo 100 px para a direita
    novo = gt.recalcular_derivadas(df, H2)
    gt.validar_gt(novo)
    assert np.allclose(novo.loc[0, gt.COLUNAS_CLIQUES].astype(float), df.loc[0, gt.COLUNAS_CLIQUES].astype(float))
    assert not np.isclose(novo.loc[0, "YW_mm"], df.loc[0, "YW_mm"])
    assert novo.loc[1, gt.COLUNAS_ROTULO].isna().all()


def test_ground_truth_de_outro_video_e_recusado(tmp_path, video_4k):
    caminho, centros = video_4k
    pasta = str(tmp_path / "gt")
    gt.salvar_gt([gt.linha_gt("video9", 5, 1, gt.ORIGEM_SISTEMATICA, None)], gt.caminho_gt("video9", pasta))
    with pytest.raises(ValueError, match="outro arquivo de vídeo"):
        gt.rotular_video(caminho, H, janela=JanelaFalsa([]), pasta=pasta,
                         amostra={"passo": 2, "deslocamento": 1, "casos_dificeis": {}})


def test_pendentes_inclui_refazer_fora_da_amostra():
    p = gt.pendentes("video2", 360, feitos={0, 15, 45}, refazer={100})
    assert (100, gt.ORIGEM_EXTRA) in p
    assert all(k not in (0, 15, 45) for k, _ in p)
    assert (359, gt.ORIGEM_DIFICIL) in p


# --- tamanho da janela ---------------------------------------------------------------

@pytest.mark.parametrize("tela, esperado", [
    (None, (1280, 3, 240)),
    ((1920, 1080), (1280, 3, 240)),       # cabe
    ((1366, 768), (1120, 2, 240)),        # notebook: zoom cai para 2×
    ((1024, 600), (821, 2, 231)),         # tela muito pequena: recorte menor
])
def test_ajustar_a_tela(tela, esperado):
    assert gt.ajustar_a_tela(tela) == esperado


def test_ajuste_cabe_na_tela():
    for tela in ((1280, 720), (1366, 768), (1536, 864), (1024, 600)):
        larg, zoom, lado = gt.ajustar_a_tela(tela)
        alt_util = tela[1] - gt.MARGEM_TELA[1]
        assert larg * ALTURA_ORIGINAL / LARGURA_ORIGINAL + gt.ALTURA_FAIXA <= alt_util
        assert lado * zoom + gt.ALTURA_FAIXA <= alt_util
        assert zoom >= gt.ZOOM_MIN


# --- frente/trás trocadas ---------------------------------------------------------------

def _trajetoria_reta(psi_graus=0.0, n=5):
    """Robô andando 330 mm por segundo (30 quadros) na direção de ψ."""
    linhas = []
    a = np.radians(psi_graus)
    for i in range(n):
        X, Y = -600 + 330 * i * np.cos(a), 300 * np.sin(a) + 330 * i * np.sin(a)
        linhas.append({"k": 15 + 30 * i, "visivel": 1, "XW_mm": X, "YW_mm": Y, "psi_rad": a})
    return pd.DataFrame(linhas)


def test_sem_suspeitas_numa_trajetoria_coerente():
    assert gt.suspeitas_frente(_trajetoria_reta(30)) == []


def test_um_clique_trocado_vira_salto_de_psi():
    df = _trajetoria_reta(30)
    df.loc[2, "psi_rad"] = wrap(df.loc[2, "psi_rad"] + np.pi)
    s = gt.suspeitas_frente(df)
    assert {(x["k_a"], x["k_b"]) for x in s} == {(45, 75), (75, 105)}


def test_frente_invertida_em_tudo_aponta_contra_o_movimento():
    df = _trajetoria_reta(30)
    df["psi_rad"] = wrap(df["psi_rad"] + np.pi)
    s = gt.suspeitas_frente(df)
    assert len(s) == 4 and all("contra o deslocamento" in x["motivo"] for x in s)


def test_parado_nao_gera_suspeita():
    df = _trajetoria_reta(30)
    df[["XW_mm", "YW_mm"]] = 0.0
    df["psi_rad"] = wrap(df["psi_rad"] + np.pi)          # sem deslocamento não dá para julgar
    assert gt.suspeitas_frente(df) == []


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, dtype=float)))
