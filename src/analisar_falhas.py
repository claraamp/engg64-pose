"""Etapa 3 — análise de falhas: oclusão, borda e reflexo, provocados em quadros reais.

Responsável: Júlia.

Nos dois vídeos, com os parâmetros do pipeline, nenhum quadro fica inválido
(docs/selecao.md). Para saber como o pipeline falha, este script provoca as
falhas em quadros reais e mede o que a seleção faz:

    - oclusão: apaga uma fração do marcador na máscara (uma ponta, um lado ou
      uma faixa no meio, que o parte em dois);
    - borda: leva o marcador até a borda do quadro e além dela;
    - reflexo: clareia o marcador no quadro colorido (todo ele ou uma mancha)
      antes da segmentação.

Para cada caso: se o quadro continua válido, o motivo da rejeição, e, quando
ainda é aceito, quanto a pose erra em relação à do quadro original (centroide
em mm no piso, pela H_L, e θI em graus). Uma pose errada aceita é a falha
grave; um quadro inválido é a falha esperada.

Também gera a figura de exemplos de segmentação do relatório (quadro RGB,
máscara e marcador selecionado, três quadros por vídeo).

Uso:
    python src/analisar_falhas.py                       # vídeos de data/, 1 quadro a cada 5
    python src/analisar_falhas.py data/video1.MP4 --passo 15
    python src/analisar_falhas.py --so-figura           # só a figura de exemplos

Saídas em results/falhas/: falhas.csv (uma linha por quadro e caso) e
exemplos_segmentacao.png/.pdf.
"""

from __future__ import annotations

import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import pose  # noqa: E402
import segmentacao  # noqa: E402
from comparar_segmentacao import amostrar  # noqa: E402
from convencoes import ESCALA  # noqa: E402
from inspecionar_videos import PASTA_SAIDA, listar_videos, nome_video  # noqa: E402

PASSO_QUADROS = 5

# Frações do marcador apagadas na oclusão.
FRACOES_OCLUSAO = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
MODOS_OCLUSAO = ("ponta", "lado", "faixa")

# Quanto do marcador passa da borda do quadro (fração da largura da caixa).
# −0,1 é o controle: o marcador a 10% da largura (~7 px) antes da borda, sem tocá-la.
FRACOES_BORDA = (-0.1, 0.0, 0.1, 0.25, 0.5)

# Reflexo: "soma" soma Δ aos três canais; "clareia" mistura com o branco
# (q + a·(255 − q)) no marcador todo; "mancha" faz o mesmo com a = 0,8 num
# disco no centro do marcador que cobre a fração dada da área dele.
NIVEIS_REFLEXO = {
    "soma": (30, 60, 90, 120),
    "clareia": (0.1, 0.2, 0.3, 0.4),
    "mancha": (0.1, 0.25, 0.5),
}
A_MANCHA = 0.8

# Exemplos da figura do relatório: (vídeo, k, o que mostra, recorte inclui a cruz).
# k = 265: maior LED dos dois vídeos (33 px); k = 674 (video1) e 307 (video2):
# marcador mais perto da cruz; video2, k = 100: o quadro com reflexo em que o
# HSV perde metade do marcador (docs/segmentacao.md).
EXEMPLOS = (
    ("video1", 0, "robô na borda", False),
    ("video1", 265, "LED do robô", False),
    ("video1", 674, "perto da cruz", True),
    ("video2", 0, "início", False),
    ("video2", 100, "reflexo", False),
    ("video2", 307, "perto da cruz", True),
)
RECORTE_MIN = (300, 200)   # recorte mínimo da figura (largura, altura), px no quadro reduzido; proporção 3:2
FOLGA_RECORTE = 25

COLUNAS = [
    "video", "k",
    "falha",               # str   oclusao_<modo>, borda ou reflexo_<modo>
    "nivel",               # float fração apagada, fração fora da borda, Δ, a ou fração da mancha
    "valido",              # int   1 se a seleção ainda devolve um marcador
    "motivo",              # str   "" ou um de segmentacao.MOTIVOS_REJEICAO
    "erro_c_mm",           # float distância no piso até o centroide do quadro original (NaN se inválido)
    "erro_theta_graus",    # float |θI − θI original|, módulo 180° (NaN se inválido)
    "retido",              # float fração do marcador original que continua na máscara (só reflexo)
]


def _selecionar(mascara: np.ndarray):
    limpa, rotulos, lista = segmentacao.limpar_e_listar(mascara)
    return segmentacao.selecionar_marcador(limpa, None, (rotulos, lista))


def _pose(marcador: np.ndarray, H: np.ndarray):
    uc, vc, th = pose.pose_imagem(marcador, ESCALA)
    X, Y = pose.imagem_para_mundo(uc, vc, H)
    return float(np.ravel(X)[0]), float(np.ravel(Y)[0]), th


def _erros(marcador, ref, H, desloc_px=(0.0, 0.0)):
    """(erro do centroide em mm, erro de θI em graus) em relação à pose de referência.

    desloc_px: deslocamento (u, v) em px do quadro reduzido aplicado de propósito
    (caso da borda), descontado antes de comparar.
    """
    if marcador is None:
        return np.nan, np.nan
    uc, vc, th = pose.pose_imagem(marcador, ESCALA)
    uc -= desloc_px[0] / ESCALA
    vc -= desloc_px[1] / ESCALA
    X, Y = pose.imagem_para_mundo(uc, vc, H)
    dth = np.degrees(abs(th - ref[2])) % 180
    return float(np.hypot(np.ravel(X)[0] - ref[0], np.ravel(Y)[0] - ref[1])), float(min(dth, 180 - dth))


def ocluir(mascara: np.ndarray, marcador: np.ndarray, modo: str, fracao: float) -> np.ndarray:
    """Apaga da máscara a região que cobre `fracao` dos pixels do marcador.

    A região é limitada por retas perpendiculares (ponta, faixa) ou paralelas
    (lado) ao eixo maior do marcador, como a borda de um objeto que passa por
    cima dele:
        ponta  o que fica além de uma reta perpendicular ao eixo, numa ponta;
        lado   o que fica além de uma reta paralela ao eixo, num lado;
        faixa  uma faixa perpendicular ao eixo, centrada no centroide, que
               parte o marcador em dois.
    Só os pixels perto do marcador (caixa com 10 px de folga) são apagados.
    """
    if modo not in MODOS_OCLUSAO:
        raise ValueError(f"modo {modo!r} não está em {MODOS_OCLUSAO}")
    e = pose.elipse_equivalente(marcador)
    c, s = np.cos(e.theta), np.sin(e.theta)
    x, y, w, h = cv2.boundingRect(marcador)
    vs, us = np.nonzero(marcador[y:y + h, x:x + w])
    vs, us = vs + y, us + x
    y0, x0 = max(y - 10, 0), max(x - 10, 0)
    y1, x1 = min(y + h + 10, mascara.shape[0]), min(x + w + 10, mascara.shape[1])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ao_longo = (xx - e.u) * c + (yy - e.v) * s
    atraves = -(xx - e.u) * s + (yy - e.v) * c
    if modo == "ponta":
        corte = np.quantile((us - e.u) * c + (vs - e.v) * s, 1 - fracao)
        regiao = ao_longo > corte
    elif modo == "lado":
        corte = np.quantile(-(us - e.u) * s + (vs - e.v) * c, 1 - fracao)
        regiao = atraves > corte
    else:
        meia = np.quantile(np.abs((us - e.u) * c + (vs - e.v) * s), fracao)
        regiao = np.abs(ao_longo) <= meia
    saida = mascara.copy()
    saida[y0:y1, x0:x1][regiao] = 0
    return saida


def levar_a_borda(mascara: np.ndarray, marcador: np.ndarray, fracao: float) -> tuple[np.ndarray, float]:
    """Desloca a máscara para a esquerda até `fracao` da largura do marcador sair do quadro.

    fracao = 0: o marcador encosta na borda; < 0: fica a essa fração da
    largura antes dela. Saída: (máscara deslocada, deslocamento em u, px).
    """
    x, _, w, _ = cv2.boundingRect(marcador)
    dx = -x - fracao * w
    M = np.float32([[1, 0, round(dx)], [0, 1, 0]])
    deslocada = cv2.warpAffine(mascara, M, (mascara.shape[1], mascara.shape[0]),
                               flags=cv2.INTER_NEAREST, borderValue=0)
    return deslocada, float(round(dx))


def refletir(quadro: np.ndarray, marcador: np.ndarray, modo: str, nivel: float) -> np.ndarray:
    """Clareia o marcador no quadro BGR, como um reflexo de lâmpada.

    soma     soma `nivel` aos três canais (satura em 255);
    clareia  q + nivel·(255 − q) no marcador todo;
    mancha   q + A_MANCHA·(255 − q) num disco no centro do marcador com
             `nivel` da área dele.
    A região é o marcador dilatado de 2 px, para pegar a borda dele também.
    """
    regiao = cv2.dilate(marcador, np.ones((5, 5), np.uint8)) > 0
    if modo == "mancha":
        e = pose.elipse_equivalente(marcador)
        raio = np.sqrt(nivel * np.count_nonzero(marcador) / np.pi)
        disco = np.zeros(marcador.shape, np.uint8)
        cv2.circle(disco, (round(e.u), round(e.v)), max(int(round(raio)), 1), 1, thickness=-1)
        regiao &= disco > 0
    q = quadro[regiao].astype(np.float32)
    if modo == "soma":
        novo = q + nivel
    elif modo == "clareia":
        novo = q + nivel * (255 - q)
    elif modo == "mancha":
        novo = q + A_MANCHA * (255 - q)
    else:
        raise ValueError(f"modo {modo!r} não está em {tuple(NIVEIS_REFLEXO)}")
    saida = quadro.copy()
    saida[regiao] = np.clip(np.rint(novo), 0, 255).astype(np.uint8)
    return saida


def avaliar_quadro(video: str, k: int, quadro: np.ndarray, H: np.ndarray) -> list[dict]:
    mascara = segmentacao.segmentar(quadro)
    marcador, _ = _selecionar(mascara)
    if marcador is None:
        return []
    ref = _pose(marcador, H)
    n_marcador = np.count_nonzero(marcador)
    linhas = []

    def linha(falha, nivel, sel, estado, desloc=(0.0, 0.0), retido=np.nan):
        e_c, e_t = _erros(sel, ref, H, desloc)
        linhas.append({"video": video, "k": k, "falha": falha, "nivel": nivel,
                       "valido": int(sel is not None), "motivo": estado["motivo"],
                       "erro_c_mm": e_c, "erro_theta_graus": e_t, "retido": retido})

    for modo in MODOS_OCLUSAO:
        for f in FRACOES_OCLUSAO:
            sel, est = _selecionar(ocluir(mascara, marcador, modo, f))
            linha(f"oclusao_{modo}", f, sel, est)
    for f in FRACOES_BORDA:
        m, dx = levar_a_borda(mascara, marcador, f)
        sel, est = _selecionar(m)
        linha("borda", f, sel, est, desloc=(dx, 0.0))
    for modo, niveis in NIVEIS_REFLEXO.items():
        for n in niveis:
            m = segmentacao.segmentar(refletir(quadro, marcador, modo, n))
            retido = np.count_nonzero((m > 0) & (marcador > 0)) / n_marcador
            sel, est = _selecionar(m)
            linha(f"reflexo_{modo}", n, sel, est, retido=retido)
    return linhas


def _fmt(x, casas=2):
    return "—" if not np.isfinite(x) else f"{x:.{casas}f}".replace(".", ",")


def tabela(df: pd.DataFrame, falhas: list[str], com_retido: bool = False) -> str:
    cab = "| Falha | Nível | Quadros | Válidos | Motivos de rejeição | Erro do centroide (mm): mediana / máx " \
          "| Erro de θI (°): mediana / máx |"
    sep = "|---|---|---|---|---|---|---|"
    if com_retido:
        cab = cab.replace("| Quadros", "| Marcador retido: mediana / mín | Quadros")
        sep += "---|"
    linhas = [cab, sep]
    for falha in falhas:
        for nivel, x in df[df.falha == falha].groupby("nivel", sort=True):
            motivos = x.motivo[x.motivo != ""].value_counts()
            texto = ", ".join(f"{m}: {n}" for m, n in motivos.items()) or "—"
            v = x[x.valido == 1]
            ret = (f"| {100 * x.retido.median():.0f}% / {100 * x.retido.min():.0f}% " if com_retido else "")
            linhas.append(
                f"| {falha} | {_fmt(nivel, 2)} {ret}| {len(x)} | {100 * x.valido.mean():.0f}% | {texto} "
                f"| {_fmt(v.erro_c_mm.median(), 1)} / {_fmt(v.erro_c_mm.max(), 1)} "
                f"| {_fmt(v.erro_theta_graus.median(), 1)} / {_fmt(v.erro_theta_graus.max(), 1)} |")
    return "\n".join(linhas)


def recorte_exemplo(mascara: np.ndarray, marcador: np.ndarray | None, com_cruz: bool) -> tuple[slice, slice]:
    """Recorte 3:2 que contém o marcador, tudo o que a segmentar() marcou e, se pedido, a janela da cruz."""
    from comparar_segmentacao import JANELA_CRUZ
    altura, largura = mascara.shape
    vs, us = np.nonzero(mascara if marcador is None else (mascara | marcador))
    if len(us) == 0:
        us, vs = np.array([largura // 2]), np.array([altura // 2])
    u0, v0, u1, v1 = us.min(), vs.min(), us.max() + 1, vs.max() + 1
    if com_cruz:
        c = [round(x * ESCALA) for x in JANELA_CRUZ]
        u0, v0, u1, v1 = min(u0, c[0]), min(v0, c[1]), max(u1, c[2]), max(v1, c[3])
    u0, v0, u1, v1 = u0 - FOLGA_RECORTE, v0 - FOLGA_RECORTE, u1 + FOLGA_RECORTE, v1 + FOLGA_RECORTE
    w = max(u1 - u0, RECORTE_MIN[0], 1.5 * (v1 - v0))
    w = int(min(w, largura, 1.5 * altura))
    h = int(round(w / 1.5))
    cu, cv_ = (u0 + u1) / 2, (v0 + v1) / 2
    x0 = int(np.clip(round(cu - w / 2), 0, largura - w))
    y0 = int(np.clip(round(cv_ - h / 2), 0, altura - h))
    return slice(y0, y0 + h), slice(x0, x0 + w)


def figura_exemplos(caminhos: dict, destino: str, exemplos=EXEMPLOS) -> None:
    """Quadro RGB, máscara da segmentar() e marcador selecionado, em recortes em torno do marcador.

    caminhos: nome do vídeo -> caminho do arquivo. Uma linha por vídeo, três
    exemplos por linha, cada um com os três painéis. Tamanho de duas colunas
    do IEEEconf (7,16 pol), para o figure* do relatório.
    """
    por_video = {}
    for video, k, legenda, com_cruz in exemplos:
        por_video.setdefault(video, []).append((k, legenda, com_cruz))
    videos = [v for v in por_video if v in caminhos]
    n_col = 3 * max(len(por_video[v]) for v in videos)
    plt.rcParams.update({"font.size": 6})
    fig, eixos = plt.subplots(len(videos), n_col, figsize=(7.16, 0.7 * len(videos) + 0.2), squeeze=False)
    for i, video in enumerate(videos):
        ks = {k for k, _, _ in por_video[video]}
        quadros = {k: q for k, q in amostrar(caminhos[video], 10 ** 9, extras=ks) if k in ks}
        for j, (k, legenda, com_cruz) in enumerate(por_video[video]):
            q = quadros[k]
            mascara = segmentacao.segmentar(q)
            marcador, _ = _selecionar(mascara)
            fatia = recorte_exemplo(mascara, marcador, com_cruz)
            sel = marcador if marcador is not None else np.zeros_like(mascara)
            paineis = (cv2.cvtColor(q[fatia], cv2.COLOR_BGR2RGB), mascara[fatia], sel[fatia])
            for p, (img, titulo) in enumerate(zip(paineis, ("RGB", "máscara", "selecionado"))):
                ax = eixos[i, 3 * j + p]
                ax.imshow(img, cmap=None if p == 0 else "gray", vmin=0, vmax=255, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(titulo, fontsize=6, pad=2)
                if p == 1:
                    ax.set_xlabel(f"{video}, k = {k}: {legenda}", fontsize=6, labelpad=2)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.08, wspace=0.04, hspace=0.3)
    os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
    for ext in (".png", ".pdf"):
        fig.savefig(destino + ext, dpi=300)
    plt.close(fig)


def main(videos: list[str], H: np.ndarray, passo: int = PASSO_QUADROS, saida: str = PASTA_SAIDA,
         so_figura: bool = False):
    pasta = os.path.join(saida, "falhas")
    os.makedirs(pasta, exist_ok=True)
    figura_exemplos({nome_video(c): c for c in videos}, os.path.join(pasta, "exemplos_segmentacao"))
    print(f"Figura -> {pasta}/exemplos_segmentacao.png e .pdf")
    if so_figura:
        return None
    linhas = []
    for caminho in videos:
        for k, quadro in amostrar(caminho, passo):
            linhas += avaliar_quadro(nome_video(caminho), k, quadro, H)
    df = pd.DataFrame(linhas, columns=COLUNAS)
    df.to_csv(os.path.join(pasta, "falhas.csv"), index=False, float_format="%.4f", encoding="utf-8")
    n = df.drop_duplicates(["video", "k"]).shape[0]
    print(f"Saídas em {pasta}/ ({n} quadros)\n")
    print(tabela(df, [f"oclusao_{m}" for m in MODOS_OCLUSAO]))
    print()
    print(tabela(df, ["borda"]))
    print()
    print(tabela(df, [f"reflexo_{m}" for m in NIVEIS_REFLEXO], com_retido=True))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="*", help="vídeos a avaliar (padrão: todos de data/)")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--passo", type=int, default=PASSO_QUADROS, help="um quadro a cada N")
    ap.add_argument("--saida", default=PASTA_SAIDA, help="pasta de saída")
    ap.add_argument("--so-figura", action="store_true", help="só a figura de exemplos")
    a = ap.parse_args()
    videos = a.videos or listar_videos()
    if not videos:
        raise SystemExit("Nenhum vídeo encontrado em data/")
    main(videos, np.loadtxt(a.H), a.passo, a.saida, a.so_figura)
