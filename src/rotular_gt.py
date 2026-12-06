"""Ground truth manual: rótulo do marcador numa amostra de quadros.

Responsável: Amanda.

Para cada quadro da amostra, quem rotula clica nas duas pontas do eixo maior
do marcador (a caixa vermelha): primeiro no meio do lado curto voltado para a
FRENTE do robô (o lado da barra preta do sensor), depois no meio do lado curto
oposto. Daí saem o centroide (ponto médio), o θI e, pela H_L, (XW, YW) e o ψ
já sem a ambiguidade de 180°.

O rótulo não usa a segmentação nem nada do pipeline, para ser independente
dele e servir de base às métricas (avaliacao.selecoes_incorretas e erros de
pose). Protocolo completo em docs/ground_truth.md.

Uso (na sua máquina, com tela: precisa de janela do OpenCV, não roda no Colab):
    python src/rotular_gt.py data/video1.MP4              # rotula; retoma de onde parou
    python src/rotular_gt.py data/video1.MP4 --refazer 345 375
    python src/rotular_gt.py data/video1.MP4 --listar     # só lista os k da amostra
    python src/rotular_gt.py data/video1.MP4 --revisar    # folha de conferência em results/

Controles:
    visão geral   clique perto do marcador para abrir o zoom
    zoom          1º clique: ponta da FRENTE; 2º clique: ponta de TRÁS
    Enter/Espaço  aceita o quadro           r    refaz os cliques
    Esc           volta à visão geral       n    marcador não visível (visivel = 0)
    p             pula o quadro (sem rótulo; aparece de novo na próxima vez)
    q             salva e sai (fechar a janela também)
O CSV é gravado a cada quadro aceito, então dá para parar e continuar depois.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import pandas as pd

from convencoes import (ALTURA_ORIGINAL, CSV_DECIMAIS, CSV_ENCODING, LARGURA_ORIGINAL,
                        para_original, para_reduzida, wrap_pi)
from inspecionar_videos import nome_video
from pose import imagem_para_mundo

# ---------------------------------------------------------------------------
# Amostra
# ---------------------------------------------------------------------------

# Um quadro a cada 30 (~1 s de vídeo), como no card: 22 quadros no video1 e
# 12 no video2. O deslocamento de 15 deixa a amostra fora dos quadros com
# k múltiplo de 10, que foram usados para escolher a ESCALA e o
# LIMIAR_VERMELHO (escolher_escala.py e comparar_segmentacao.py, 1 a cada 10).
# Assim as métricas não são medidas nos mesmos quadros usados para ajustar.
PASSO_GT = 30
DESLOCAMENTO_GT = 15

# Casos difíceis rotulados além da amostra sistemática (coluna origem):
# video1, k = 0: robô cortado na borda inferior; video2, k = 0 e 359: robô
# parado em cima da cruz do piso, com só um pedaço dela visível.
CASOS_DIFICEIS = {"video1": (0,), "video2": (0, 359)}

ORIGEM_SISTEMATICA = "sistematica"
ORIGEM_DIFICIL = "caso_dificil"
ORIGEM_EXTRA = "extra"          # quadro fora da amostra pedido com --refazer

# ---------------------------------------------------------------------------
# Arquivo
# ---------------------------------------------------------------------------

# O ground truth é dado feito à mão e pequeno: fica no git (exceção no
# .gitignore), ao contrário dos vídeos e dos resultados.
PASTA_GT = "data/ground_truth"
PASTA_REVISAO = "results/ground_truth"

COLUNAS_GT = [
    "video",        # str   nome do vídeo sem extensão
    "k",            # int   índice do quadro (convenção do CSV: OpenCV, com a lista de edição)
    "origem",       # str   "sistematica", "caso_dificil" ou "extra"
    "visivel",      # int   1 = marcador rotulado; 0 = não visível (resto vazio)
    "u_frente_px",  # float ponta da frente do eixo maior, em 3840×2160
    "v_frente_px",
    "u_tras_px",    # float ponta de trás
    "v_tras_px",
    "uc_px",        # float centroide = ponto médio das pontas, em 3840×2160
    "vc_px",
    "thetaI_rad",   # float eixo maior na imagem, (−π/2, π/2], mesma convenção do CSV
    "XW_mm",        # float centroide no mundo (H_L)
    "YW_mm",
    "psi_rad",      # float de trás para a frente no mundo, (−π, π], sem ambiguidade
]
COLUNAS_ROTULO = COLUNAS_GT[4:]   # ficam NaN quando visivel = 0

# Pontas a menos disto (px) são clique duplo por engano, não um eixo.
DIST_MIN_PONTAS_PX = 5.0

# ---------------------------------------------------------------------------
# Janela
# ---------------------------------------------------------------------------

# Visão geral: o quadro inteiro reduzido para esta largura (1280 × 720,
# fator 1/3). Diminua com --largura se a tela for pequena.
LARGURA_VISAO = 1280

# Zoom: recorte de LADO_ZOOM × LADO_ZOOM px do original, ampliado ZOOM vezes
# sem interpolação (cada pixel vira um bloco 3 × 3; 720 × 720 na tela).
# O marcador tem ~130 × 70 px no original, então cabe com folga mesmo se o
# clique da visão geral cair a ~50 px do centro dele.
LADO_ZOOM = 240
ZOOM = 3

TECLAS_ACEITAR = (13, 10, 32)     # Enter (Windows: 13; Linux: 10) e Espaço
TECLA_ESC = 27

# Cores (BGR)
COR_FRENTE = (0, 255, 0)
COR_TRAS = (255, 128, 0)
COR_CENTRO = (0, 255, 255)
COR_TEXTO = (255, 255, 255)
COR_FAIXA = (40, 40, 40)

# Revisão: recorte em volta do centroide rotulado, no tamanho original. 400 px
# mostram a barra do sensor junto com o marcador, para conferir a frente.
LADO_REVISAO = 400
COLUNAS_REVISAO = 6


# ---------------------------------------------------------------------------
# Amostra e rótulo (sem janela; testáveis)
# ---------------------------------------------------------------------------

def origem_do_quadro(video: str, k: int, passo: int = PASSO_GT,
                     deslocamento: int = DESLOCAMENTO_GT,
                     casos_dificeis: dict | None = None) -> str | None:
    """Se o quadro k entra na amostra, de onde ele vem; senão None."""
    casos = CASOS_DIFICEIS if casos_dificeis is None else casos_dificeis
    if k in casos.get(video, ()):
        return ORIGEM_DIFICIL
    if k % passo == deslocamento % passo:
        return ORIGEM_SISTEMATICA
    return None


def amostra_k(video: str, n_quadros: int, **kw) -> list[tuple[int, str]]:
    """Lista (k, origem) dos quadros da amostra num vídeo com n_quadros."""
    return [(k, o) for k in range(n_quadros)
            if (o := origem_do_quadro(video, k, **kw)) is not None]


def rotulo_de_pontos(frente, tras, H: np.ndarray) -> dict:
    """Pontas do eixo maior (px, 3840×2160) -> colunas de COLUNAS_ROTULO.

    Centroide = ponto médio. thetaI = direção do eixo levada para
    (−π/2, π/2]. psi = direção de trás para a frente no mundo, em (−π, π].
    """
    uf, vf = map(float, frente)
    ut, vt = map(float, tras)
    if np.hypot(uf - ut, vf - vt) < DIST_MIN_PONTAS_PX:
        raise ValueError("as duas pontas estão quase no mesmo lugar")
    uc, vc = (uf + ut) / 2, (vf + vt) / 2
    direcao = np.arctan2(vf - vt, uf - ut)
    thetaI = float(wrap_pi(2 * direcao) / 2)     # eixo, sem sentido: (−π/2, π/2]
    X, Y = imagem_para_mundo([uc, uf, ut], [vc, vf, vt], H)
    psi = float(wrap_pi(np.arctan2(Y[1] - Y[2], X[1] - X[2])))
    return {"u_frente_px": uf, "v_frente_px": vf, "u_tras_px": ut, "v_tras_px": vt,
            "uc_px": uc, "vc_px": vc, "thetaI_rad": thetaI,
            "XW_mm": float(X[0]), "YW_mm": float(Y[0]), "psi_rad": psi}


def linha_gt(video: str, k: int, origem: str, rotulo: dict | None) -> dict:
    """Uma linha do CSV. rotulo=None -> marcador não visível (visivel = 0)."""
    linha = {"video": video, "k": int(k), "origem": origem, "visivel": int(rotulo is not None)}
    linha.update({c: (np.nan if rotulo is None else rotulo[c]) for c in COLUNAS_ROTULO})
    return linha


def validar_gt(df: pd.DataFrame) -> None:
    """Falha cedo se o DataFrame não segue COLUNAS_GT e as regras do visivel."""
    if list(df.columns) != COLUNAS_GT:
        raise ValueError(f"colunas {list(df.columns)} != {COLUNAS_GT}")
    if df["k"].duplicated().any():
        raise ValueError(f"k repetido: {sorted(df.loc[df['k'].duplicated(), 'k'])}")
    if not df["visivel"].isin([0, 1]).all():
        raise ValueError("visivel deve ser 0 ou 1")
    rot = df[COLUNAS_ROTULO]
    if rot[df["visivel"] == 0].notna().any().any():
        raise ValueError("quadro com visivel = 0 tem rótulo preenchido (deve ficar vazio)")
    if rot[df["visivel"] == 1].isna().any().any():
        raise ValueError("quadro com visivel = 1 tem rótulo vazio")
    if df["video"].nunique() > 1:
        raise ValueError("um arquivo de ground truth por vídeo")


def salvar_gt(linhas, caminho: str) -> pd.DataFrame:
    """Grava o ground truth (ordenado por k) checando o formato."""
    df = pd.DataFrame(list(linhas), columns=COLUNAS_GT).sort_values("k").reset_index(drop=True)
    df["k"] = df["k"].astype(int)
    df["visivel"] = df["visivel"].astype(int)
    validar_gt(df)
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    df.to_csv(caminho, index=False, float_format=CSV_DECIMAIS, encoding=CSV_ENCODING)
    return df


def carregar_gt(caminho: str) -> pd.DataFrame:
    """Lê um CSV de ground truth e confere o formato."""
    df = pd.read_csv(caminho, encoding=CSV_ENCODING)
    validar_gt(df)
    return df


def caminho_gt(video: str, pasta: str = PASTA_GT) -> str:
    return os.path.join(pasta, f"{video}_gt.csv")


# ---------------------------------------------------------------------------
# Coordenadas da janela <-> original
# ---------------------------------------------------------------------------

def tela_para_original(x, y, fator: float, origem=(0, 0)):
    """Pixel da janela -> px no original. A janela mostra o original (a partir
    de `origem`) multiplicado por `fator`, com a convenção de centro de pixel
    de convencoes.para_original()."""
    u, v = para_original(x, y, fator)
    return u + origem[0], v + origem[1]


def original_para_tela(u, v, fator: float, origem=(0, 0)):
    """Inverso de tela_para_original()."""
    return para_reduzida(u - origem[0], v - origem[1], fator)


def origem_zoom(u: float, v: float, lado: int = LADO_ZOOM,
                largura: int = LARGURA_ORIGINAL, altura: int = ALTURA_ORIGINAL) -> tuple[int, int]:
    """Canto superior esquerdo (inteiro) do recorte centrado em (u, v), dentro do quadro."""
    x0 = int(np.clip(round(u) - lado // 2, 0, largura - lado))
    y0 = int(np.clip(round(v) - lado // 2, 0, altura - lado))
    return x0, y0


# ---------------------------------------------------------------------------
# Anotador: estado de um quadro (sem janela; a janela só mostra e repassa eventos)
# ---------------------------------------------------------------------------

class Anotador:
    """Cliques e teclas de um quadro -> pontas do eixo maior.

    Estados: "geral" (quadro inteiro reduzido), "zoom" (recorte ampliado,
    esperando os cliques) e "confirmar" (duas pontas marcadas).
    tecla() devolve "aceitar", "nao_visivel", "pular", "sair" ou None.
    """

    def __init__(self, quadro: np.ndarray, titulo: str = "",
                 largura_visao: int = LARGURA_VISAO, lado_zoom: int = LADO_ZOOM, zoom: int = ZOOM):
        if quadro.shape[:2] != (ALTURA_ORIGINAL, LARGURA_ORIGINAL):
            raise ValueError(f"quadro {quadro.shape[1]}×{quadro.shape[0]}; o rótulo é em "
                             f"{LARGURA_ORIGINAL}×{ALTURA_ORIGINAL}")
        self.quadro = quadro
        self.titulo = titulo
        self.fator_visao = largura_visao / LARGURA_ORIGINAL
        self.lado_zoom = lado_zoom
        self.zoom = zoom
        self.estado = "geral"
        self.origem = None          # canto do recorte do zoom
        self.pontos: list[tuple[float, float]] = []
        self._visao = None          # cache do quadro reduzido

    def clique(self, x: float, y: float) -> None:
        if self.estado == "geral":
            u, v = tela_para_original(x, y, self.fator_visao)
            self.origem = origem_zoom(u, v, self.lado_zoom)
            self.estado = "zoom"
        elif self.estado == "zoom":
            self.pontos.append(tela_para_original(x, y, self.zoom, self.origem))
            if len(self.pontos) == 2:
                if np.hypot(*np.subtract(*self.pontos)) < DIST_MIN_PONTAS_PX:
                    self.pontos = []        # clique duplo: ignora e espera de novo
                else:
                    self.estado = "confirmar"

    def tecla(self, codigo: int):
        c = codigo & 0xFF
        if c == ord("q"):
            return "sair"
        if c == ord("n"):
            return "nao_visivel"
        if c == ord("p"):
            return "pular"
        if c == ord("r"):
            self.pontos = []
            self.estado = "zoom" if self.origem is not None else "geral"
        elif c == TECLA_ESC:
            self.pontos = []
            self.origem = None
            self.estado = "geral"
        elif c in TECLAS_ACEITAR and self.estado == "confirmar":
            return "aceitar"
        return None

    # --- desenho -----------------------------------------------------------

    def imagem(self) -> np.ndarray:
        """O que a janela deve mostrar agora."""
        if self.estado == "geral":
            if self._visao is None:
                self._visao = cv2.resize(self.quadro, None, fx=self.fator_visao, fy=self.fator_visao,
                                         interpolation=cv2.INTER_AREA)
            img = self._visao.copy()
            texto = "clique perto do marcador | n: nao visivel | p: pula | q: sai"
        else:
            x0, y0 = self.origem
            L = self.lado_zoom
            recorte = self.quadro[y0:y0 + L, x0:x0 + L]
            img = cv2.resize(recorte, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_NEAREST)
            self._desenhar_pontos(img)
            if self.estado == "zoom":
                qual = "FRENTE (lado da barra do sensor)" if not self.pontos else "TRAS"
                texto = f"clique na ponta da {qual} | Esc: volta | r: refaz"
            else:
                texto = "Enter/Espaco: aceita | r: refaz | Esc: volta"
        return self._faixa(img, f"{self.titulo}  {texto}")

    def _desenhar_pontos(self, img: np.ndarray) -> None:
        pts = [original_para_tela(u, v, self.zoom, self.origem) for u, v in self.pontos]
        cores = (COR_FRENTE, COR_TRAS)
        if len(pts) == 2:
            a = tuple(int(round(c)) for c in pts[1])
            b = tuple(int(round(c)) for c in pts[0])
            cv2.arrowedLine(img, a, b, COR_CENTRO, 1, cv2.LINE_AA, tipLength=0.08)
            c = ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2)
            _cruz(img, c, COR_CENTRO, 6)
        for p, cor in zip(pts, cores):
            _cruz(img, p, cor, 10)

    @staticmethod
    def _faixa(img: np.ndarray, texto: str) -> np.ndarray:
        h = 28
        saida = cv2.copyMakeBorder(img, h, 0, 0, 0, cv2.BORDER_CONSTANT, value=COR_FAIXA)
        cv2.putText(saida, texto, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TEXTO, 1, cv2.LINE_AA)
        return saida

    @property
    def deslocamento_faixa(self) -> int:
        """Altura da faixa de texto: a janela repassa y já descontado dela."""
        return 28


def _cruz(img, p, cor, r):
    x, y = (int(round(c)) for c in p)
    cv2.line(img, (x - r, y), (x + r, y), cor, 1, cv2.LINE_AA)
    cv2.line(img, (x, y - r), (x, y + r), cor, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Janela do OpenCV
# ---------------------------------------------------------------------------

class JanelaOpenCV:
    """Mostra imagens e devolve (cliques, tecla). Os testes usam uma falsa."""

    def __init__(self, nome: str = "ground truth"):
        self.nome = nome
        self._cliques: list[tuple[int, int]] = []
        cv2.namedWindow(nome, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(nome, self._mouse)
        self.deslocamento_y = 0

    def _mouse(self, evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN and y >= self.deslocamento_y:
            self._cliques.append((x, y - self.deslocamento_y))

    def mostrar(self, img: np.ndarray, deslocamento_y: int = 0) -> None:
        self.deslocamento_y = deslocamento_y
        cv2.imshow(self.nome, img)

    def eventos(self):
        tecla = cv2.waitKey(20)
        if cv2.getWindowProperty(self.nome, cv2.WND_PROP_VISIBLE) < 1:
            tecla = ord("q")            # janela fechada no X = sair
        cliques, self._cliques = self._cliques, []
        return cliques, (None if tecla < 0 else tecla)

    def fechar(self) -> None:
        cv2.destroyWindow(self.nome)


def anotar_quadro(quadro: np.ndarray, titulo: str, janela, **kw):
    """Roda o Anotador até uma decisão. Devolve (resultado, pontos)."""
    an = Anotador(quadro, titulo, **kw)
    while True:
        janela.mostrar(an.imagem(), an.deslocamento_faixa)
        cliques, tecla = janela.eventos()
        for x, y in cliques:
            an.clique(x, y)
        if tecla is not None:
            r = an.tecla(tecla)
            if r is not None:
                return r, list(an.pontos)


# ---------------------------------------------------------------------------
# Laços por vídeo
# ---------------------------------------------------------------------------

def rotular_video(caminho: str, H: np.ndarray, janela=None, refazer=(),
                  pasta: str = PASTA_GT, amostra: dict | None = None, **kw_janela) -> pd.DataFrame:
    """Percorre o vídeo em ordem (o k é o do OpenCV, sem seek) e pede o rótulo
    dos quadros da amostra que ainda não têm. Grava após cada quadro.

    `amostra`: argumentos de origem_do_quadro() (passo, deslocamento,
    casos_dificeis). Devolve o ground truth do vídeo.
    """
    video = nome_video(caminho)
    destino = caminho_gt(video, pasta)
    linhas = {}
    if os.path.exists(destino):
        linhas = {int(r["k"]): r.to_dict() for _, r in carregar_gt(destino).iterrows()}
    refazer = {int(k) for k in refazer}
    amostra = amostra or {}

    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise IOError(f"não abriu {caminho}")
    propria = janela is None
    if propria:
        janela = JanelaOpenCV(f"ground truth - {video}")
    k = 0
    try:
        while True:
            ok, quadro = cap.read()
            if not ok:
                break
            origem = origem_do_quadro(video, k, **amostra)
            if k in refazer:
                origem = linhas.get(k, {}).get("origem") or origem or ORIGEM_EXTRA
            if origem is not None and (k not in linhas or k in refazer):
                titulo = f"{video} k={k} ({origem})"
                resultado, pontos = anotar_quadro(quadro, titulo, janela, **kw_janela)
                if resultado == "sair":
                    break
                if resultado == "aceitar":
                    linhas[k] = linha_gt(video, k, origem, rotulo_de_pontos(pontos[0], pontos[1], H))
                elif resultado == "nao_visivel":
                    linhas[k] = linha_gt(video, k, origem, None)
                refazer.discard(k)
                if resultado in ("aceitar", "nao_visivel"):
                    salvar_gt(linhas.values(), destino)
            k += 1
    finally:
        cap.release()
        if propria:
            janela.fechar()
    if not linhas:
        return pd.DataFrame(columns=COLUNAS_GT)
    return salvar_gt(linhas.values(), destino)


def contar_quadros(caminho: str) -> int:
    """Nº de quadros que o OpenCV entrega (lendo até o fim; o cabeçalho erra)."""
    cap = cv2.VideoCapture(caminho)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def folha_revisao(caminho: str, gt: pd.DataFrame, lado: int = LADO_REVISAO,
                  colunas: int = COLUNAS_REVISAO) -> np.ndarray:
    """Mosaico com um recorte por quadro rotulado (no tamanho original), com as
    pontas e o centroide desenhados, para conferir a olho. Quadro não visível
    aparece reduzido inteiro, com o aviso."""
    pedidos = {int(r["k"]): r for _, r in gt.iterrows()}
    blocos = []
    cap = cv2.VideoCapture(caminho)
    k = 0
    while pedidos and k <= max(pedidos):
        ok, quadro = cap.read()
        if not ok:
            break
        if k in pedidos:
            blocos.append((k, _bloco_revisao(quadro, pedidos[k], lado)))
        k += 1
    cap.release()
    if not blocos:
        raise ValueError("nenhum quadro do ground truth foi encontrado no vídeo")
    blocos = [b for _, b in sorted(blocos, key=lambda t: t[0])]
    vazio = np.zeros_like(blocos[0])
    while len(blocos) % colunas:
        blocos.append(vazio)
    linhas = [np.hstack(blocos[i:i + colunas]) for i in range(0, len(blocos), colunas)]
    return np.vstack(linhas)


def _bloco_revisao(quadro: np.ndarray, r, lado: int) -> np.ndarray:
    if int(r["visivel"]) == 0:
        bloco = cv2.resize(quadro, (lado, round(lado * ALTURA_ORIGINAL / LARGURA_ORIGINAL)),
                           interpolation=cv2.INTER_AREA)
        bloco = cv2.copyMakeBorder(bloco, 0, lado - bloco.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        rotulo = "nao visivel"
    else:
        x0, y0 = origem_zoom(r["uc_px"], r["vc_px"], lado)
        bloco = quadro[y0:y0 + lado, x0:x0 + lado].copy()
        f = original_para_tela(r["u_frente_px"], r["v_frente_px"], 1, (x0, y0))
        t = original_para_tela(r["u_tras_px"], r["v_tras_px"], 1, (x0, y0))
        c = original_para_tela(r["uc_px"], r["vc_px"], 1, (x0, y0))
        cv2.arrowedLine(bloco, tuple(int(round(v)) for v in t), tuple(int(round(v)) for v in f),
                        COR_CENTRO, 1, cv2.LINE_AA, tipLength=0.1)
        _cruz(bloco, f, COR_FRENTE, 6)
        _cruz(bloco, t, COR_TRAS, 6)
        _cruz(bloco, c, COR_CENTRO, 4)
        rotulo = f"psi {np.degrees(r['psi_rad']):.0f} graus"
    cv2.putText(bloco, f"k={int(r['k'])} {rotulo}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                COR_TEXTO, 1, cv2.LINE_AA)
    cv2.rectangle(bloco, (0, 0), (lado - 1, lado - 1), COR_FAIXA, 1)
    return bloco


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Ground truth manual do marcador.")
    ap.add_argument("video", help="caminho do vídeo, ex.: data/video1.MP4")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--refazer", type=int, nargs="+", default=[], help="k a rotular de novo")
    ap.add_argument("--listar", action="store_true", help="só lista os k da amostra")
    ap.add_argument("--revisar", action="store_true",
                    help=f"grava a folha de conferência em {PASTA_REVISAO}/")
    ap.add_argument("--largura", type=int, default=LARGURA_VISAO,
                    help="largura da visão geral na tela (px)")
    ap.add_argument("--pasta", default=PASTA_GT, help="pasta dos CSVs de ground truth")
    a = ap.parse_args()
    video = nome_video(a.video)

    if a.listar:
        n = contar_quadros(a.video)
        ks = amostra_k(video, n)
        print(f"{video}: {n} quadros, {len(ks)} na amostra")
        for k, origem in ks:
            print(f"  k={k:4d}  {origem}")
        return

    if a.revisar:
        gt = carregar_gt(caminho_gt(video, a.pasta))
        os.makedirs(PASTA_REVISAO, exist_ok=True)
        destino = os.path.join(PASTA_REVISAO, f"{video}_revisao.png")
        cv2.imwrite(destino, folha_revisao(a.video, gt))
        print(f"{len(gt)} quadros ({int(gt['visivel'].sum())} visíveis) -> {destino}")
        return

    gt = rotular_video(a.video, np.loadtxt(a.H), refazer=a.refazer, pasta=a.pasta,
                       largura_visao=a.largura)
    n = contar_quadros(a.video)
    faltam = [k for k, _ in amostra_k(video, n) if k not in set(gt["k"])]
    print(f"{len(gt)} quadros rotulados ({int(gt['visivel'].sum()) if len(gt) else 0} visíveis) "
          f"-> {caminho_gt(video, a.pasta)}")
    print("faltam: " + (", ".join(map(str, faltam)) if faltam else "nenhum"))


if __name__ == "__main__":
    main()
