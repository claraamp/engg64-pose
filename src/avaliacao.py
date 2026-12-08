"""Etapa 6 — métricas: taxa de válidos, seleções incorretas, tempo por quadro.

Responsável: Amanda. Lê os CSVs com io_csv.carregar() e o ground truth com
rotular_gt.carregar_gt(). O script src/metricas_graficos.py junta tudo por
vídeo (tabela + figuras); para testar sem o pipeline, src/csv_ficticio.py.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import pose
from convencoes import wrap_pi

# Seleção incorreta = centroide a mais disto (px, 3840×2160) do centroide
# clicado. 20 px são ~22 mm no piso: ~10× a diferença típica entre pipeline e
# ground truth (1,7 px em mediana, docs/ground_truth.md) e bem menos que o
# eixo maior do marcador (~130 px). Acima disso não é ruído da segmentação: o
# pipeline escolheu outra coisa (a cruz do piso, um reflexo) ou só um pedaço
# do marcador.
TOL_SELECAO_PX = 20.0

# Nível de confiança do limite superior da taxa de seleções incorretas.
CONFIANCA = 0.95

# Tempo por quadro: arquivo ao lado do CSV de pose (uma linha por quadro).
# Não entra no CSV de pose porque o formato dele é o contrato do enunciado.
COLUNAS_TEMPOS = ["k", "tempo_s"]

# Situação de cada quadro do ground truth na comparação com o pipeline.
SITUACOES = ("correta", "incorreta", "perdida", "falso_positivo", "ausente")


def taxa_validos(df: pd.DataFrame) -> float:
    """Fração de quadros com valido = 1, em [0, 1]."""
    return float(df["valido"].mean())


def lacunas(df: pd.DataFrame) -> pd.DataFrame:
    """Sequências de quadros inválidos seguidos.

    Saída: DataFrame com k_inicio, k_fim e n_quadros, uma linha por lacuna, em
    ordem de k (vazio se todos são válidos). Uma lacuna com mais de
    pose.LACUNA_MAX_QUADROS quadros separa dois trechos (pose.dividir_trechos).
    """
    k = df["k"].to_numpy(dtype=int)
    invalido = df["valido"].to_numpy() == 0
    linhas, inicio = [], None
    for i in range(len(k)):
        if invalido[i] and inicio is None:
            inicio = i
        if inicio is not None and (i == len(k) - 1 or not invalido[i + 1]):
            linhas.append({"k_inicio": int(k[inicio]), "k_fim": int(k[i]), "n_quadros": i - inicio + 1})
            inicio = None
    return pd.DataFrame(linhas, columns=["k_inicio", "k_fim", "n_quadros"])


def comparar_com_gt(df: pd.DataFrame, ground_truth: pd.DataFrame,
                    tol_px: float = TOL_SELECAO_PX) -> pd.DataFrame:
    """Compara o pipeline com o ground truth, quadro a quadro, nos k em comum.

    ground_truth: rotular_gt.carregar_gt(). Saída: uma linha por k rotulado
    que também está no df, com origem, visivel, valido, uc/vc do pipeline e do
    GT (px, 3840×2160), erro_px (distância entre os centroides; NaN se um dos
    dois falta) e situacao:
        correta         GT visível, pipeline válido, erro ≤ tol_px
        incorreta       GT visível, pipeline válido, erro > tol_px
        perdida         GT visível, pipeline inválido
        falso_positivo  GT não visível (marcador cortado ou encoberto), pipeline válido
        ausente         GT não visível, pipeline inválido (o certo)
    """
    gt = ground_truth[["k", "origem", "visivel", "uc_px", "vc_px"]]
    pipe = df[["k", "valido", "uc_px", "vc_px"]]
    m = gt.merge(pipe, on="k", suffixes=("_gt", "")).sort_values("k").reset_index(drop=True)
    m["erro_px"] = np.hypot(m["uc_px"] - m["uc_px_gt"], m["vc_px"] - m["vc_px_gt"])
    visivel, valido = m["visivel"] == 1, m["valido"] == 1
    m["situacao"] = np.select(
        [visivel & valido & (m["erro_px"] <= tol_px), visivel & valido, visivel, valido],
        ["correta", "incorreta", "perdida", "falso_positivo"], default="ausente")
    return m[["k", "origem", "visivel", "valido", "uc_px", "vc_px", "uc_px_gt", "vc_px_gt",
              "erro_px", "situacao"]]


def selecoes_incorretas(df: pd.DataFrame, ground_truth: pd.DataFrame,
                        tol_px: float = TOL_SELECAO_PX) -> int:
    """Conta quadros válidos cujo centroide está a mais de `tol_px` do GT.

    ground_truth: rotular_gt.carregar_gt(), com uc_px/vc_px em 3840×2160 nos k
    rotulados; compara só os k em comum e com visivel = 1 (as outras
    situações, como o falso positivo, estão em comparar_com_gt()).
    """
    return int((comparar_com_gt(df, ground_truth, tol_px)["situacao"] == "incorreta").sum())


def limite_superior_taxa(n_eventos: int, n: int, confianca: float = CONFIANCA) -> float:
    """Limite superior unilateral (Clopper–Pearson) de uma taxa vista em amostra.

    Com n_eventos em n quadros, a taxa verdadeira fica abaixo do valor
    devolvido com a confiança dada. Com 0 eventos é 1 − (1 − confiança)^(1/n):
    8,4% com os 34 quadros sistemáticos, como em docs/ground_truth.md.
    Saída em [0, 1]; NaN se n = 0.
    """
    if n <= 0:
        return float("nan")
    if not 0 <= n_eventos <= n:
        raise ValueError(f"n_eventos = {n_eventos} fora de [0, {n}]")
    if n_eventos == n:
        return 1.0
    from scipy.stats import beta
    return float(beta.ppf(confianca, n_eventos + 1, n - n_eventos))


def tempo_por_quadro(tempos_s) -> dict:
    """Resumo do tempo de processamento por quadro.

    Entrada: tempos em s (um por quadro; NaN é ignorado). Saída: n, media_ms,
    mediana_ms, p95_ms, max_ms e quadros_por_s (1 / média). A média é a
    métrica pedida; a mediana e o p95 mostram se ela é puxada por poucos
    quadros lentos (o primeiro costuma ser, pela inicialização).
    """
    t = np.asarray(tempos_s, dtype=float)
    t = t[np.isfinite(t)]
    if len(t) == 0:
        return {"n": 0, "media_ms": np.nan, "mediana_ms": np.nan, "p95_ms": np.nan,
                "max_ms": np.nan, "quadros_por_s": np.nan}
    media = float(np.mean(t))
    return {"n": int(len(t)), "media_ms": 1000 * media, "mediana_ms": 1000 * float(np.median(t)),
            "p95_ms": 1000 * float(np.percentile(t, 95)), "max_ms": 1000 * float(np.max(t)),
            "quadros_por_s": 1 / media if media > 0 else np.nan}


def caminho_tempos(video: str) -> str:
    """Arquivo de tempos por quadro, ao lado do CSV de pose."""
    return f"results/{video}_tempos.csv"


def salvar_tempos(tempos_s, caminho: str, k=None) -> pd.DataFrame:
    """Grava os tempos por quadro (s) com COLUNAS_TEMPOS. k padrão: 0, 1, 2…"""
    tempos_s = np.asarray(tempos_s, dtype=float)
    k = np.arange(len(tempos_s)) if k is None else np.asarray(k, dtype=int)
    if len(k) != len(tempos_s):
        raise ValueError("k e tempos_s com tamanhos diferentes")
    df = pd.DataFrame({"k": k, "tempo_s": tempos_s})
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    df.to_csv(caminho, index=False, float_format="%.6f")
    return df


def carregar_tempos(caminho: str) -> pd.DataFrame:
    df = pd.read_csv(caminho)
    if list(df.columns) != COLUNAS_TEMPOS:
        raise ValueError(f"colunas {list(df.columns)} != {COLUNAS_TEMPOS}")
    return df


def resumo(df: pd.DataFrame, ground_truth: pd.DataFrame | None = None, tempos_s=None,
           tol_px: float = TOL_SELECAO_PX) -> dict:
    """Todas as métricas de um vídeo num dicionário (uma linha da tabela).

    Sempre: video, quadros, validos, taxa_validos, trechos, lacunas e
    maior_lacuna (quadros). Com ground_truth: comparados (GT visível e no df),
    incorretas, taxa_incorretas, limite_incorretas (superior, CONFIANCA),
    perdidas, falsos_positivos, erro_px_mediana e erro_px_max (só nas
    seleções corretas: a precisão do centroide quando o marcador certo foi
    escolhido) e o erro de ψ (psi_n, psi_mediana_graus, psi_max_graus,
    psi_frente_trocada). Com tempos_s: as chaves de tempo_por_quadro().
    """
    lac = lacunas(df)
    r = {"video": str(df["video"].iloc[0]) if len(df) else "",
         "quadros": int(len(df)), "validos": int(df["valido"].sum()),
         "taxa_validos": taxa_validos(df) if len(df) else np.nan,
         "trechos": len(pose.dividir_trechos(df["k"].to_numpy(), df["valido"].to_numpy() == 1)),
         "lacunas": int(len(lac)), "maior_lacuna": int(lac["n_quadros"].max()) if len(lac) else 0}
    if ground_truth is not None:
        c = comparar_com_gt(df, ground_truth, tol_px)
        cont = c["situacao"].value_counts()
        n_inc = int(cont.get("incorreta", 0))
        comparados = n_inc + int(cont.get("correta", 0))
        erros = c.loc[c["situacao"] == "correta", "erro_px"]
        r.update(comparados=comparados, incorretas=n_inc,
                 taxa_incorretas=n_inc / comparados if comparados else np.nan,
                 limite_incorretas=limite_superior_taxa(n_inc, comparados),
                 perdidas=int(cont.get("perdida", 0)),
                 falsos_positivos=int(cont.get("falso_positivo", 0)),
                 erro_px_mediana=float(erros.median()) if len(erros) else np.nan,
                 erro_px_max=float(erros.max()) if len(erros) else np.nan)
        r.update({f"psi_{chave if chave != 'n_frente_trocada' else 'frente_trocada'}": valor
                  for chave, valor in erro_psi(df, ground_truth).items()})
    if tempos_s is not None:
        r.update(tempo_por_quadro(tempos_s))
    return r


# --- Continuidade de ψ (card "Resolver ambiguidade de 180° em ψ") -------------

LIMIAR_SALTO_GRAUS = 90.0   # salto maior que isso entre vizinhos = frente trocada


def saltos_psi(df: pd.DataFrame, limiar_graus: float = LIMIAR_SALTO_GRAUS,
               lacuna_max: int = pose.LACUNA_MAX_QUADROS) -> pd.DataFrame:
    """Saltos de ψ entre quadros válidos vizinhos do mesmo trecho.

    |Δψ| é a menor diferença angular (wrap em (−π, π]). Um salto acima de
    `limiar_graus` (padrão 90°) entre vizinhos indica a frente trocada no meio
    de um trecho: a 30 fps o robô não gira 90° entre dois quadros. O esperado é
    nenhum. Entre trechos (lacuna longa) não compara, porque lá o robô pode
    ter girado de verdade.
    Saída: DataFrame com k_antes, k, dpsi_graus, um por salto (vazio se não há).
    """
    k = df["k"].to_numpy()
    psi = df["psi_rad"].to_numpy(dtype=float)
    linhas = []
    for idx in pose.dividir_trechos(k, df["valido"].to_numpy() == 1, lacuna_max):
        d = np.degrees(wrap_pi(np.diff(psi[idx])))
        for j in np.flatnonzero(np.abs(d) > limiar_graus):
            linhas.append({"k_antes": int(k[idx[j]]), "k": int(k[idx[j + 1]]), "dpsi_graus": float(d[j])})
    return pd.DataFrame(linhas, columns=["k_antes", "k", "dpsi_graus"])


def erro_psi(df: pd.DataFrame, ground_truth: pd.DataFrame) -> dict:
    """Erro de ψ contra o ground truth, nos k válidos no pipeline e visíveis no GT.

    ground_truth: rotular_gt.carregar_gt(), em que o ψ sai dos cliques de frente
    e trás (sem ambiguidade). Erro = |ψ − ψ_GT| em graus, em [0°, 180°].
    Saída: n (quadros comparados), mediana_graus, max_graus e
    n_frente_trocada (erro > 90°: a frente ficou do lado errado).
    """
    gt = ground_truth[ground_truth["visivel"] == 1][["k", "psi_rad"]]
    m = df[df["valido"] == 1][["k", "psi_rad"]].merge(gt, on="k", suffixes=("", "_gt"))
    erro = np.degrees(np.abs(wrap_pi(m["psi_rad"].to_numpy() - m["psi_rad_gt"].to_numpy())))
    if len(erro) == 0:
        return {"n": 0, "mediana_graus": np.nan, "max_graus": np.nan, "n_frente_trocada": 0}
    return {"n": int(len(erro)), "mediana_graus": float(np.median(erro)),
            "max_graus": float(np.max(erro)), "n_frente_trocada": int(np.sum(erro > 90.0))}
