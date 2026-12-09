"""Etapa 6: métricas (avaliacao), figuras (graficos), dados fictícios e o script."""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import avaliacao  # noqa: E402
import csv_ficticio  # noqa: E402
import graficos  # noqa: E402
import io_csv  # noqa: E402
import metricas_graficos  # noqa: E402
import rotular_gt  # noqa: E402
from convencoes import COLUNAS_CSV  # noqa: E402


def _df(valido, uc=None, vc=None, video="x"):
    """CSV de pose mínimo: válidos com pose fixa, inválidos com NaN."""
    n = len(valido)
    uc = np.full(n, 1000.0) if uc is None else np.asarray(uc, dtype=float)
    vc = np.full(n, 800.0) if vc is None else np.asarray(vc, dtype=float)
    linhas = []
    for k in range(n):
        linha = io_csv.nova_linha(video, k, 30.0)
        if valido[k]:
            linha.update(valido=1, uc_px=uc[k], vc_px=vc[k], thetaI_rad=0.1,
                         XW_mm=10.0 * k, YW_mm=0.0, psi_rad=0.0)
        linhas.append(linha)
    return pd.DataFrame(linhas)[COLUNAS_CSV]


def _gt(ks, visivel, uc=1000.0, vc=800.0):
    linhas = []
    for k, vis in zip(ks, visivel):
        rot = rotular_gt.rotulo_de_pontos((uc + 60, vc), (uc - 60, vc), np.loadtxt(csv_ficticio.CAMINHO_H)) if vis else None
        linhas.append(rotular_gt.linha_gt("x", 100, k, "sistematica", rot))
    return pd.DataFrame(linhas, columns=rotular_gt.COLUNAS_GT)


# --- avaliacao ----------------------------------------------------------------

def test_lacunas():
    df = _df([1, 0, 0, 1, 1, 0])
    lac = avaliacao.lacunas(df)
    assert lac.to_dict("records") == [{"k_inicio": 1, "k_fim": 2, "n_quadros": 2},
                                      {"k_inicio": 5, "k_fim": 5, "n_quadros": 1}]
    assert avaliacao.lacunas(_df([1, 1])).empty


def test_comparar_com_gt_classifica_as_cinco_situacoes():
    uc = [1000, 1000, 1000, 1000, 1000, 1000]
    uc[1] = 1000 + 25                      # 25 px > 20: incorreta
    uc[5] = 1000 + 20                      # exatamente 20 px: ainda correta
    df = _df([1, 1, 0, 1, 0, 1], uc=uc)
    gt = _gt([0, 1, 2, 3, 4, 5], [1, 1, 1, 0, 0, 1])
    c = avaliacao.comparar_com_gt(df, gt)
    assert list(c["situacao"]) == ["correta", "incorreta", "perdida", "falso_positivo", "ausente", "correta"]
    assert c.loc[1, "erro_px"] == pytest.approx(25.0)
    assert avaliacao.selecoes_incorretas(df, gt) == 1
    assert avaliacao.selecoes_incorretas(df, gt, tol_px=30) == 0


def test_comparar_ignora_k_do_gt_fora_do_csv():
    df = _df([1, 1])
    gt = _gt([0, 1, 50], [1, 1, 1])        # k = 50 não está no CSV (--max-quadros)
    assert list(avaliacao.comparar_com_gt(df, gt)["k"]) == [0, 1]


def test_limite_superior_taxa():
    # 0 eventos: 1 − 0,05^(1/n), os números de docs/ground_truth.md
    assert avaliacao.limite_superior_taxa(0, 34) == pytest.approx(1 - 0.05 ** (1 / 34))
    assert avaliacao.limite_superior_taxa(0, 34) == pytest.approx(0.084, abs=5e-4)
    assert avaliacao.limite_superior_taxa(0, 100) == pytest.approx(0.0295, abs=5e-4)
    assert 0.05 < avaliacao.limite_superior_taxa(1, 34) < 0.2
    assert avaliacao.limite_superior_taxa(5, 5) == 1.0
    assert np.isnan(avaliacao.limite_superior_taxa(0, 0))
    with pytest.raises(ValueError):
        avaliacao.limite_superior_taxa(6, 5)


def test_tempo_por_quadro():
    r = avaliacao.tempo_por_quadro([0.01, 0.02, 0.03, np.nan])
    assert r["n"] == 3
    assert r["media_ms"] == pytest.approx(20.0)
    assert r["mediana_ms"] == pytest.approx(20.0)
    assert r["max_ms"] == pytest.approx(30.0)
    assert r["quadros_por_s"] == pytest.approx(50.0)
    vazio = avaliacao.tempo_por_quadro([])
    assert vazio["n"] == 0 and np.isnan(vazio["media_ms"])


def test_tempos_ida_e_volta(tmp_path):
    caminho = str(tmp_path / "r" / "v_tempos.csv")
    avaliacao.salvar_tempos([0.01, 0.02], caminho)
    df = avaliacao.carregar_tempos(caminho)
    assert list(df["k"]) == [0, 1]
    assert np.allclose(df["tempo_s"], [0.01, 0.02])
    pd.DataFrame({"k": [0], "ms": [1.0]}).to_csv(caminho, index=False)
    with pytest.raises(ValueError):
        avaliacao.carregar_tempos(caminho)
    with pytest.raises(ValueError):
        avaliacao.salvar_tempos([0.01], caminho, k=[0, 1])


# --- dados fictícios ------------------------------------------------------------

@pytest.fixture(scope="module")
def ficticio():
    d = csv_ficticio.simular()
    df = pd.DataFrame(d["pose"])[COLUNAS_CSV].astype({"k": int, "valido": int})
    io_csv.validar(df)
    gt = pd.DataFrame(d["gt"], columns=rotular_gt.COLUNAS_GT).astype(
        {"n_quadros_video": int, "k": int, "visivel": int})
    rotular_gt.validar_gt(gt)
    return df, gt, d["tempos_s"]


def test_ficticio_tem_os_defeitos_postos_de_proposito(ficticio):
    df, gt, tempos = ficticio
    r = avaliacao.resumo(df, gt, tempos)
    assert r["quadros"] == 900
    assert r["trechos"] == 2                              # a LACUNA separa dois trechos
    assert r["maior_lacuna"] >= csv_ficticio.LACUNA[1] - csv_ficticio.LACUNA[0] + 1
    assert r["saltos_psi"] == 0
    assert r["incorretas"] == 2                           # 195 e 615 estão na amostra; 250 não
    assert r["falsos_positivos"] == 1                     # QUADRO_CORTADO
    assert r["erro_px_mediana"] < 5                       # só ruído nas seleções corretas
    assert r["psi_frente_trocada"] == 0
    assert r["psi_mediana_graus"] < 3
    assert r["psi_max_graus"] < 10                        # sem os quadros da cruz (seriam ~50°)
    assert r["psi_n"] == r["amostra"] - r["incorretas_amostra"]
    assert 25 < r["tempo_media_ms"] < 40 and r["tempo_n"] == 900
    assert r["limite_incorretas"] > r["taxa_incorretas"]
    assert avaliacao.saltos_psi(df).empty


def test_amostra_so_com_quadros_sistematicos():
    # k = 0 e 1 sistemáticos e corretos; k = 2 caso difícil e incorreto
    df = _df([1, 1, 1], uc=[1000, 1000, 1100])
    gt = _gt([0, 1, 2], [1, 1, 1])
    gt.loc[2, "origem"] = "caso_dificil"
    r = avaliacao.resumo(df, gt)
    assert r["incorretas"] == 1                           # conta em todos os rotulados
    assert r["amostra"] == 2 and r["incorretas_amostra"] == 0
    assert r["limite_incorretas"] == pytest.approx(1 - 0.05 ** (1 / 2))


def test_amostra_nao_conta_perdidos_nem_cortados():
    df = _df([1, 0, 1])
    gt = _gt([0, 1, 2], [1, 1, 0])                        # k = 1 perdido, k = 2 cortado
    r = avaliacao.resumo(df, gt)
    assert (r["amostra"], r["perdidas"], r["falsos_positivos"]) == (1, 1, 1)


def test_resumo_geral_soma_os_videos(ficticio):
    df, gt, tempos = ficticio
    um = avaliacao.resumo(df, gt, tempos)
    todos = avaliacao.resumo_geral([(df, gt, tempos), (df, gt, tempos)])
    assert todos["video"] == "todos"
    for chave in ("quadros", "validos", "trechos", "incorretas", "amostra", "perdidas", "saltos_psi", "tempo_n"):
        assert todos[chave] == 2 * um[chave]
    assert todos["maior_lacuna"] == um["maior_lacuna"]
    assert todos["limite_incorretas"] < um["limite_incorretas"]   # amostra maior, limite menor
    assert todos["erro_px_mediana"] == pytest.approx(um["erro_px_mediana"])
    sem_gt = avaliacao.resumo_geral([(df, None, None)])
    assert "amostra" not in sem_gt and "tempo_n" not in sem_gt


def test_ficticio_segue_a_trajetoria_verdadeira(ficticio):
    df, _, _ = ficticio
    v = csv_ficticio.simular()["verdade"]
    ok = (df["valido"] == 1).to_numpy().copy()
    ok[list(csv_ficticio.QUADROS_CRUZ)] = False
    erro = np.hypot(df["XW_mm"].to_numpy()[ok] - v["XW_mm"][ok], df["YW_mm"].to_numpy()[ok] - v["YW_mm"][ok])
    assert np.median(erro) < 5                            # ~1,5 px de ruído ≈ 2 mm


def test_ficticio_curto_ainda_respeita_os_contratos(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = csv_ficticio.gerar(n=120)                        # sem a lacuna nem a 2ª cruz
    assert len(io_csv.carregar("results/ficticio_pose.csv")) == len(df) == 120
    assert len(avaliacao.carregar_tempos("results/ficticio_tempos.csv")) == 120
    assert len(rotular_gt.carregar_gt(csv_ficticio.CAMINHO_GT)) == 4   # k = 15, 45, 75, 105


# --- graficos -------------------------------------------------------------------

def test_por_trecho_liga_lacunas_curtas_e_quebra_as_longas():
    valido = [1, 0, 1] + [0] * 20 + [1, 1]
    df = _df(valido)
    x, = graficos.por_trecho(df, df["k"])
    assert np.array_equal(x, [0, 2, np.nan, 23, 24], equal_nan=True)
    vazio, = graficos.por_trecho(_df([0, 0]), np.zeros(2))
    assert len(vazio) == 0


def test_quebrar_saltos():
    x, y = graficos.quebrar_saltos([0, 1, 2], [89.0, -89.0, -88.0], 90.0)
    assert np.array_equal(x, [0, np.nan, 1, 2], equal_nan=True)
    assert np.array_equal(y, [89.0, np.nan, -89.0, -88.0], equal_nan=True)


def test_tempo_usa_k_quando_t_s_falta():
    df = _df([1, 1])
    assert graficos.tempo(df)[1] == "t (s)"
    df["t_s"] = np.nan
    t, rotulo = graficos.tempo(df)
    assert rotulo == "quadro k" and list(t) == [0, 1]


def test_figuras_sem_e_com_gt(ficticio, tmp_path):
    df, gt, _ = ficticio
    import matplotlib.pyplot as plt
    for fig in (graficos.temporais_imagem(df), graficos.temporais_mundo(df, gt),
                graficos.trajetoria(df), graficos.validade(_df([1] * 5))):
        plt.close(fig)
    caminhos = graficos.salvar_figuras(df, str(tmp_path), gt)
    assert len(caminhos) == 2 * len(graficos.FIGURAS)
    assert all(os.path.getsize(c) > 0 for c in caminhos)


def test_psi_do_gt_cai_na_curva_desenrolada(ficticio):
    df, gt, _ = ficticio
    g = graficos._gt_visivel(df, gt)
    g = g[~g["k"].isin(csv_ficticio.QUADROS_CRUZ)]       # ali o pipeline pegou a cruz
    psi_gt = graficos._psi_gt_continuo(df, g)
    psi = graficos.psi_continuo_graus(df)
    k = df["k"].to_numpy()
    ok = np.isfinite(psi)
    ref = np.interp(g["k"], k[ok], psi[ok])
    assert np.max(np.abs(psi_gt - ref)) < 15             # nenhum ponto 360° fora da curva


# --- script ---------------------------------------------------------------------

def test_tabela_tem_linha_todos_com_mais_de_um_video(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv_ficticio.gerar()
    resumos = metricas_graficos.avaliar_todos(["ficticio", "ficticio"], None)
    assert [r["video"] for r in resumos] == ["ficticio", "ficticio", "todos"]
    assert resumos[2]["amostra"] == 2 * resumos[0]["amostra"]
    assert len(metricas_graficos.avaliar_todos(["ficticio"], None)) == 1


def test_tabela_markdown():
    t = metricas_graficos.tabela_markdown([{"video": "v1", "quadros": 10, "taxa_validos": 0.987}])
    linha = t.splitlines()[2]
    assert linha.startswith("| v1 | 10 | 98,7% |")
    assert "—" in linha


def test_script_no_ficticio(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    csv_ficticio.gerar()
    r = metricas_graficos.avaliar("ficticio", str(tmp_path / "fig"))
    assert r["incorretas"] == 2 and "tempo_media_ms" in r
    saida = capsys.readouterr().out
    assert "k=195: incorreta" in saida and "k=615: incorreta" in saida
    assert len(os.listdir(tmp_path / "fig")) == 2 * len(graficos.FIGURAS)
