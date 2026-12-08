"""Ground truth manual: rótulo do marcador numa amostra de quadros.

Responsável: Amanda.

Para cada quadro da amostra, quem rotula clica nas duas pontas do eixo maior
do marcador (a caixa vermelha), na borda de fora do vermelho: primeiro no meio
do lado curto voltado para a FRENTE do robô (o lado da barra preta do sensor),
depois no meio do lado curto oposto. Daí saem o centroide (ponto médio), o θI
e, pela H_L, (XW, YW) e o ψ já sem a ambiguidade de 180°.

O rótulo não usa a segmentação nem nada do pipeline, para ser independente
dele e servir de base às métricas (avaliacao.selecoes_incorretas e erros de
pose). Protocolo completo em docs/ground_truth.md.

Uso (na sua máquina, com tela: precisa de janela do OpenCV, não roda no Colab):
    python src/rotular_gt.py data/video1.MP4              # rotula; retoma de onde parou
    python src/rotular_gt.py data/video1.MP4 --refazer 345 375
    python src/rotular_gt.py data/video1.MP4 --listar     # só lista os k da amostra
    python src/rotular_gt.py data/video1.MP4 --revisar    # conferência: folha + suspeitas
    python src/rotular_gt.py data/video1.MP4 --recalcular # refaz XW, YW, ψ com a H atual

Controles:
    visão geral   clique perto do marcador para abrir o zoom
    zoom          1º clique: ponta da FRENTE; 2º clique: ponta de TRÁS
    Enter/Espaço  aceita o quadro           r    refaz os cliques
    Esc           volta à visão geral       n    marcador não visível ou cortado (visivel = 0)
    p             pula o quadro (sem rótulo; aparece de novo na próxima vez)
    q             salva e sai (fechar a janela também)
O CSV é gravado a cada quadro aceito, então dá para parar e continuar depois.
A janela se ajusta à tela no Windows; para mudar à mão: --largura, --zoom, --lado-zoom.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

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
# Com passo 10 e deslocamento 5 (--passo 10 --deslocamento 5) a amostra
# continua fora desses quadros e passa a ~100 quadros (ver docs/ground_truth.md).
PASSO_GT = 30
DESLOCAMENTO_GT = 15

# Casos difíceis rotulados além da amostra sistemática (coluna origem):
# video1, k = 0: robô cortado na borda inferior (o marcador aparece inteiro); video2, k = 0 e 359: robô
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
    "video",           # str   nome do vídeo sem extensão
    "n_quadros_video", # int   quadros que o OpenCV entrega do vídeo rotulado (confere se é o mesmo vídeo)
    "k",               # int   índice do quadro (convenção do CSV: OpenCV, com a lista de edição)
    "origem",          # str   "sistematica", "caso_dificil" ou "extra"
    "visivel",         # int   1 = marcador rotulado; 0 = não visível ou cortado (resto vazio)
    "u_frente_px",     # float ponta da frente do eixo maior, em 3840×2160
    "v_frente_px",
    "u_tras_px",       # float ponta de trás
    "v_tras_px",
    "uc_px",           # float centroide = ponto médio das pontas, em 3840×2160
    "vc_px",
    "thetaI_rad",      # float eixo maior na imagem, (−π/2, π/2], mesma convenção do CSV
    "XW_mm",           # float centroide no mundo (H_L do piso; ver limitação no doc)
    "YW_mm",
    "psi_rad",         # float de trás para a frente no mundo, (−π, π], sem ambiguidade
]
COLUNAS_ROTULO = COLUNAS_GT[5:]   # ficam NaN quando visivel = 0
COLUNAS_CLIQUES = ["u_frente_px", "v_frente_px", "u_tras_px", "v_tras_px"]

# Pontas a menos disto (px) são clique duplo por engano, não um eixo.
DIST_MIN_PONTAS_PX = 5.0

# Gravação: o repositório pode estar numa pasta sincronizada (OneDrive), que
# trava o arquivo por um instante durante o upload. Tenta de novo antes de
# desistir; a troca é atômica, então o CSV nunca fica pela metade.
TENTATIVAS_GRAVAR = 8
ESPERA_GRAVAR_S = 0.5

# ---------------------------------------------------------------------------
# Conferência de frente/trás (--revisar)
# ---------------------------------------------------------------------------

# Medido nos dois vídeos com o pipeline (todos os quadros): em 30 quadros o
# robô gira no máximo 58° (video1) e 32° (video2), anda sempre (330–365 mm) e
# nunca de ré: a direção do deslocamento fica a menos de 60° do eixo em 97–100%
# do tempo e nunca a mais de 120°. Então, entre rótulos vizinhos:
SALTO_MAX_PSI_GRAUS = 120.0        # ψ não muda mais que isso em até DK_VIZINHOS quadros
DESVIO_MAX_MOVIMENTO_GRAUS = 90.0  # ψ não aponta contra o deslocamento
DESLOC_MIN_MM = 100.0              # abaixo disso a direção do deslocamento não é confiável
DK_VIZINHOS = 30

# ---------------------------------------------------------------------------
# Janela
# ---------------------------------------------------------------------------

# Visão geral: o quadro inteiro reduzido para esta largura (1280 × 720,
# fator 1/3). Zoom: recorte de LADO_ZOOM × LADO_ZOOM px do original, ampliado
# ZOOM vezes sem interpolação (cada pixel vira um bloco 3 × 3; 720 × 720).
# O marcador tem ~130 × 70 px no original, então cabe com folga mesmo se o
# clique da visão geral cair a ~50 px do centro dele. Se a tela for menor, o
# ajustar_a_tela() reduz esses valores.
LARGURA_VISAO = 1280
LADO_ZOOM = 240
ZOOM = 3
ZOOM_MIN = 2
LADO_ZOOM_MIN = 160
ALTURA_FAIXA = 28              # faixa de texto no topo da janela
MARGEM_TELA = (40, 110)        # (largura, altura) reservadas a bordas, título e barra de tarefas

TECLAS_ACEITAR = (13, 10, 32)  # Enter (Windows: 13; Linux: 10) e Espaço
TECLA_ESC = 27
QUADROS_ENTRE_EVENTOS = 15     # ao pular quadros, deixa a janela responder a cada tantos

# Cores (BGR)
COR_FRENTE = (0, 255, 0)
COR_TRAS = (255, 128, 0)
COR_CENTRO = (0, 255, 255)
COR_TEXTO = (255, 255, 255)
COR_FAIXA = (40, 40, 40)
COR_ALERTA = (0, 0, 255)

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


def linha_gt(video: str, n_quadros_video: int, k: int, origem: str, rotulo: dict | None) -> dict:
    """Uma linha do CSV. rotulo=None -> marcador não visível (visivel = 0)."""
    linha = {"video": video, "n_quadros_video": int(n_quadros_video), "k": int(k),
             "origem": origem, "visivel": int(rotulo is not None)}
    linha.update({c: (np.nan if rotulo is None else rotulo[c]) for c in COLUNAS_ROTULO})
    return linha


def validar_gt(df: pd.DataFrame) -> None:
    """Falha cedo se o DataFrame não segue COLUNAS_GT e as regras do formato."""
    if list(df.columns) != COLUNAS_GT:
        raise ValueError(f"colunas {list(df.columns)} != {COLUNAS_GT}")
    if df["video"].nunique() > 1 or df["n_quadros_video"].nunique() > 1:
        raise ValueError("um arquivo de ground truth por vídeo (video e n_quadros_video únicos)")
    if df["k"].duplicated().any():
        raise ValueError(f"k repetido: {sorted(df.loc[df['k'].duplicated(), 'k'])}")
    if len(df) and not df["k"].between(0, int(df["n_quadros_video"].iloc[0]) - 1).all():
        raise ValueError("k fora do vídeo")
    if not df["visivel"].isin([0, 1]).all():
        raise ValueError("visivel deve ser 0 ou 1")
    rot = df[COLUNAS_ROTULO]
    vis = df[df["visivel"] == 1]
    if rot[df["visivel"] == 0].notna().any().any():
        raise ValueError("quadro com visivel = 0 tem rótulo preenchido (deve ficar vazio)")
    if rot[df["visivel"] == 1].isna().any().any():
        raise ValueError("quadro com visivel = 1 tem rótulo vazio")
    # cliques dentro da imagem (centro de pixel: de −0,5 a tamanho − 0,5)
    for col, tam in (("u_frente_px", LARGURA_ORIGINAL), ("u_tras_px", LARGURA_ORIGINAL),
                     ("v_frente_px", ALTURA_ORIGINAL), ("v_tras_px", ALTURA_ORIGINAL)):
        if not vis[col].between(-0.5, tam - 0.5).all():
            raise ValueError(f"{col} fora da imagem {LARGURA_ORIGINAL}×{ALTURA_ORIGINAL}")
    # centroide coerente com as pontas (pega edição à mão do CSV)
    meio_u = (vis["u_frente_px"] + vis["u_tras_px"]) / 2
    meio_v = (vis["v_frente_px"] + vis["v_tras_px"]) / 2
    if not (np.allclose(vis["uc_px"], meio_u, atol=1e-3) and np.allclose(vis["vc_px"], meio_v, atol=1e-3)):
        raise ValueError("uc_px/vc_px não é o ponto médio das pontas: use --recalcular")


def _gravar_atomico(df: pd.DataFrame, caminho: str, tentativas: int = TENTATIVAS_GRAVAR,
                    espera_s: float = ESPERA_GRAVAR_S) -> None:
    """Grava num temporário ao lado e troca pelo destino. Se a pasta estiver
    sincronizando (arquivo travado), espera e tenta de novo."""
    pasta = os.path.dirname(caminho) or "."
    os.makedirs(pasta, exist_ok=True)
    temp = os.path.join(pasta, f".{os.path.basename(caminho)}.tmp")
    df.to_csv(temp, index=False, float_format=CSV_DECIMAIS, encoding=CSV_ENCODING)
    for i in range(tentativas):
        try:
            os.replace(temp, caminho)
            return
        except PermissionError:
            if i == tentativas - 1:
                raise PermissionError(
                    f"não consegui gravar {caminho} (arquivo travado: OneDrive ou o arquivo aberto "
                    f"em outro programa?). O rótulo ficou em {temp}; renomeie-o depois.") from None
            time.sleep(espera_s)


def salvar_gt(linhas, caminho: str) -> pd.DataFrame:
    """Grava o ground truth (ordenado por k) checando o formato."""
    df = pd.DataFrame(list(linhas), columns=COLUNAS_GT).sort_values("k").reset_index(drop=True)
    for c in ("n_quadros_video", "k", "visivel"):
        df[c] = df[c].astype(int)
    validar_gt(df)
    _gravar_atomico(df, caminho)
    return df


def carregar_gt(caminho: str) -> pd.DataFrame:
    """Lê um CSV de ground truth e confere o formato."""
    df = pd.read_csv(caminho, encoding=CSV_ENCODING)
    validar_gt(df)
    return df


def caminho_gt(video: str, pasta: str = PASTA_GT) -> str:
    return os.path.join(pasta, f"{video}_gt.csv")


def recalcular_derivadas(df: pd.DataFrame, H: np.ndarray) -> pd.DataFrame:
    """Refaz centroide, θI, XW, YW e ψ a partir dos cliques (ex.: se a H mudar)."""
    novo = df.copy()
    for i, r in novo[novo["visivel"] == 1].iterrows():
        rot = rotulo_de_pontos((r["u_frente_px"], r["v_frente_px"]), (r["u_tras_px"], r["v_tras_px"]), H)
        for c in COLUNAS_ROTULO:
            novo.at[i, c] = rot[c]
    return novo


def conferir_video(df: pd.DataFrame, n_quadros: int, caminho_csv: str = "") -> None:
    """Falha se o ground truth foi feito num vídeo com outro nº de quadros."""
    if len(df) and int(df["n_quadros_video"].iloc[0]) != n_quadros:
        raise ValueError(
            f"{caminho_csv or 'o ground truth'} foi feito num vídeo com "
            f"{int(df['n_quadros_video'].iloc[0])} quadros, mas este tem {n_quadros}: "
            "é outro arquivo de vídeo (recodificado?). Os k não batem.")


def suspeitas_frente(df: pd.DataFrame) -> list[dict]:
    """Pares de rótulos vizinhos que indicam frente e trás trocadas.

    Duas regras (limiares medidos nos vídeos, ver constantes): ψ que muda mais
    de SALTO_MAX_PSI_GRAUS entre vizinhos, ou ψ médio que aponta a mais de
    DESVIO_MAX_MOVIMENTO_GRAUS do deslocamento. Devolve dicts com k_a, k_b e o
    motivo; quem rotula confere os dois quadros na folha de revisão.
    """
    vis = df[df["visivel"] == 1].sort_values("k")
    saida = []
    for (_, a), (_, b) in zip(vis.iterrows(), vis.iloc[1:].iterrows()):
        if b["k"] - a["k"] > DK_VIZINHOS:
            continue
        salto = float(np.degrees(abs(wrap_pi(b["psi_rad"] - a["psi_rad"]))))
        if salto > SALTO_MAX_PSI_GRAUS:
            saida.append({"k_a": int(a["k"]), "k_b": int(b["k"]),
                          "motivo": f"psi muda {salto:.0f} graus em {int(b['k'] - a['k'])} quadros"})
            continue
        dX, dY = b["XW_mm"] - a["XW_mm"], b["YW_mm"] - a["YW_mm"]
        if np.hypot(dX, dY) < DESLOC_MIN_MM:
            continue
        psi_medio = a["psi_rad"] + wrap_pi(b["psi_rad"] - a["psi_rad"]) / 2
        desvio = float(np.degrees(abs(wrap_pi(np.arctan2(dY, dX) - psi_medio))))
        if desvio > DESVIO_MAX_MOVIMENTO_GRAUS:
            saida.append({"k_a": int(a["k"]), "k_b": int(b["k"]),
                          "motivo": f"psi aponta {desvio:.0f} graus contra o deslocamento (o robo nao anda de re)"})
    return saida


# ---------------------------------------------------------------------------
# Coordenadas da janela <-> original; tamanho da janela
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


def tamanho_tela() -> tuple[int, int] | None:
    """(largura, altura) da tela principal nas mesmas unidades da janela do
    OpenCV (no Windows, já com a escala de exibição aplicada). None se não der
    para saber (fora do Windows)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        u32 = ctypes.windll.user32
        return int(u32.GetSystemMetrics(0)), int(u32.GetSystemMetrics(1))
    except Exception:  # noqa: BLE001  (sem a API, segue com os padrões)
        return None


def ajustar_a_tela(tela: tuple[int, int] | None, largura_visao: int = LARGURA_VISAO,
                   zoom: int = ZOOM, lado_zoom: int = LADO_ZOOM) -> tuple[int, int, int]:
    """Reduz a visão geral e o zoom para caberem na tela (descontadas bordas,
    título e barra de tarefas). Nunca aumenta. Devolve (largura_visao, zoom, lado_zoom)."""
    if tela is None:
        return largura_visao, zoom, lado_zoom
    larg_util = tela[0] - MARGEM_TELA[0]
    alt_util = tela[1] - MARGEM_TELA[1] - ALTURA_FAIXA
    largura_visao = int(min(largura_visao, larg_util, alt_util * LARGURA_ORIGINAL / ALTURA_ORIGINAL))
    lado_tela = min(larg_util, alt_util)
    while zoom > ZOOM_MIN and lado_zoom * zoom > lado_tela:
        zoom -= 1
    if lado_zoom * zoom > lado_tela:
        lado_zoom = max(LADO_ZOOM_MIN, lado_tela // zoom)
    return largura_visao, zoom, lado_zoom


# ---------------------------------------------------------------------------
# Anotador: estado de um quadro (sem janela; a janela só mostra e repassa eventos)
# ---------------------------------------------------------------------------

class Anotador:
    """Cliques e teclas de um quadro -> pontas do eixo maior.

    Estados: "geral" (quadro inteiro reduzido), "zoom" (recorte ampliado,
    esperando os cliques) e "confirmar" (duas pontas marcadas).
    tecla() devolve "aceitar", "nao_visivel", "pular", "sair" ou None.
    """

    deslocamento_faixa = ALTURA_FAIXA    # a janela repassa y já descontado da faixa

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
            texto = "clique perto do marcador | n: nao visivel/cortado | p: pula | q: sai"
        else:
            x0, y0 = self.origem
            L = self.lado_zoom
            recorte = self.quadro[y0:y0 + L, x0:x0 + L]
            img = cv2.resize(recorte, None, fx=self.zoom, fy=self.zoom, interpolation=cv2.INTER_NEAREST)
            self._desenhar_pontos(img)
            if self.estado == "zoom":
                qual = "FRENTE (lado do sensor)" if not self.pontos else "TRAS"
                texto = f"borda externa do vermelho, ponta da {qual} | Esc: volta | r: refaz"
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
        saida = cv2.copyMakeBorder(img, ALTURA_FAIXA, 0, 0, 0, cv2.BORDER_CONSTANT, value=COR_FAIXA)
        cv2.putText(saida, texto, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COR_TEXTO, 1, cv2.LINE_AA)
        return saida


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
        self.deslocamento_y = 0
        self.fechada = False
        cv2.namedWindow(nome, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(nome, self._mouse)

    def _mouse(self, evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN and y >= self.deslocamento_y:
            self._cliques.append((x, y - self.deslocamento_y))

    def mostrar(self, img: np.ndarray, deslocamento_y: int = 0) -> None:
        self.deslocamento_y = deslocamento_y
        cv2.imshow(self.nome, img)

    def _foi_fechada(self) -> bool:
        try:
            return cv2.getWindowProperty(self.nome, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def eventos(self):
        tecla = cv2.waitKey(20)
        if self._foi_fechada():
            self.fechada = True
            tecla = ord("q")            # janela fechada no X = sair
        cliques, self._cliques = self._cliques, []
        return cliques, (None if tecla < 0 else tecla)

    def ocioso(self) -> bool:
        """Deixa a janela responder enquanto o vídeo é lido. False se foi fechada."""
        cv2.waitKey(1)
        if self._foi_fechada():
            self.fechada = True
        return not self.fechada

    def fechar(self) -> None:
        if not self.fechada:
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

def contar_quadros(caminho: str) -> int:
    """Nº de quadros que o OpenCV entrega (lendo até o fim; o cabeçalho erra)."""
    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise IOError(f"não abriu {caminho}")
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def pendentes(video: str, n_quadros: int, feitos, refazer=(), amostra: dict | None = None) -> list[tuple[int, str]]:
    """(k, origem) que ainda precisam de rótulo, em ordem."""
    feitos = set(feitos)
    refazer = set(refazer)
    lista = [(k, o) for k, o in amostra_k(video, n_quadros, **(amostra or {})) if k not in feitos]
    ja = {k for k, _ in lista}
    lista += [(k, ORIGEM_EXTRA) for k in refazer if k not in ja and 0 <= k < n_quadros]
    return sorted(lista)


def rotular_video(caminho: str, H: np.ndarray, janela=None, refazer=(),
                  pasta: str = PASTA_GT, amostra: dict | None = None,
                  n_quadros: int | None = None, **kw_janela) -> pd.DataFrame:
    """Percorre o vídeo em ordem (o k é o do OpenCV, sem seek) e pede o rótulo
    dos quadros da amostra que ainda não têm. Grava após cada quadro.

    `amostra`: argumentos de origem_do_quadro() (passo, deslocamento,
    casos_dificeis). `n_quadros`: se None, conta lendo o vídeo. Devolve o
    ground truth do vídeo.
    """
    video = nome_video(caminho)
    destino = caminho_gt(video, pasta)
    n = contar_quadros(caminho) if n_quadros is None else n_quadros
    linhas = {}
    if os.path.exists(destino):
        existente = carregar_gt(destino)
        conferir_video(existente, n, destino)
        linhas = {int(r["k"]): r.to_dict() for _, r in existente.iterrows()}
    refazer = {int(k) for k in refazer}
    falta = pendentes(video, n, set(linhas) - refazer, refazer, amostra)
    origem_de = {k: (linhas.get(k, {}).get("origem") or o) for k, o in falta}
    if not falta:
        return salvar_gt(linhas.values(), destino) if linhas else pd.DataFrame(columns=COLUNAS_GT)

    cap = cv2.VideoCapture(caminho)
    if not cap.isOpened():
        raise IOError(f"não abriu {caminho}")
    propria = janela is None
    if propria:
        janela = JanelaOpenCV(f"ground truth - {video}")
    feitos_agora = 0
    try:
        for k in range(falta[-1][0] + 1):
            if not cap.grab():          # pular quadro sem converter é mais rápido
                break
            if k not in origem_de:
                if k % QUADROS_ENTRE_EVENTOS == 0 and not janela.ocioso():
                    break               # janela fechada enquanto o vídeo era lido
                continue
            ok, quadro = cap.retrieve()
            if not ok:
                break
            origem = origem_de[k]
            feitos_agora += 1
            titulo = f"{video} k={k} ({origem}) {feitos_agora}/{len(falta)}"
            resultado, pontos = anotar_quadro(quadro, titulo, janela, **kw_janela)
            if resultado == "sair":
                break
            if resultado == "aceitar":
                linhas[k] = linha_gt(video, n, k, origem, rotulo_de_pontos(pontos[0], pontos[1], H))
            elif resultado == "nao_visivel":
                linhas[k] = linha_gt(video, n, k, origem, None)
            if resultado in ("aceitar", "nao_visivel"):
                salvar_gt(linhas.values(), destino)
    finally:
        cap.release()
        if propria:
            janela.fechar()
    if not linhas:
        return pd.DataFrame(columns=COLUNAS_GT)
    return salvar_gt(linhas.values(), destino)


def folha_revisao(caminho: str, gt: pd.DataFrame, lado: int = LADO_REVISAO,
                  colunas: int = COLUNAS_REVISAO, destacar=()) -> np.ndarray:
    """Mosaico com um recorte por quadro rotulado (no tamanho original), com as
    pontas e o centroide desenhados, para conferir a olho. Quadro não visível
    aparece reduzido inteiro, com o aviso. Os k em `destacar` ganham borda e
    texto em vermelho (suspeitas de frente/trás)."""
    pedidos = {int(r["k"]): r for _, r in gt.iterrows()}
    destacar = set(destacar)
    blocos = []
    cap = cv2.VideoCapture(caminho)
    for k in range(max(pedidos) + 1 if pedidos else 0):
        if not cap.grab():
            break
        if k in pedidos:
            ok, quadro = cap.retrieve()
            if ok:
                blocos.append((k, _bloco_revisao(quadro, pedidos[k], lado, k in destacar)))
    cap.release()
    if not blocos:
        raise ValueError("nenhum quadro do ground truth foi encontrado no vídeo")
    blocos = [b for _, b in sorted(blocos, key=lambda t: t[0])]
    vazio = np.zeros_like(blocos[0])
    while len(blocos) % colunas:
        blocos.append(vazio)
    linhas = [np.hstack(blocos[i:i + colunas]) for i in range(0, len(blocos), colunas)]
    return np.vstack(linhas)


def _bloco_revisao(quadro: np.ndarray, r, lado: int, destaque: bool = False) -> np.ndarray:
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
    cor = COR_ALERTA if destaque else COR_TEXTO
    texto = f"k={int(r['k'])} {rotulo}" + ("  CONFERIR" if destaque else "")
    cv2.putText(bloco, texto, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1, cv2.LINE_AA)
    cv2.rectangle(bloco, (0, 0), (lado - 1, lado - 1), COR_ALERTA if destaque else COR_FAIXA,
                  3 if destaque else 1)
    return bloco


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Ground truth manual do marcador.")
    ap.add_argument("video", help="caminho do vídeo, ex.: data/video1.MP4")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--refazer", type=int, nargs="+", default=[], help="k a rotular de novo")
    ap.add_argument("--listar", action="store_true", help="só lista os k da amostra")
    ap.add_argument("--revisar", action="store_true",
                    help=f"folha de conferência em {PASTA_REVISAO}/ e suspeitas de frente/trás")
    ap.add_argument("--recalcular", action="store_true",
                    help="refaz centroide, θI, XW, YW e ψ a partir dos cliques, com a H atual")
    ap.add_argument("--largura", type=int, help=f"largura da visão geral (padrão {LARGURA_VISAO}, ajustada à tela)")
    ap.add_argument("--zoom", type=int, help=f"ampliação do zoom (padrão {ZOOM}, ajustada à tela)")
    ap.add_argument("--lado-zoom", type=int, help=f"lado do recorte do zoom em px do vídeo (padrão {LADO_ZOOM})")
    ap.add_argument("--passo", type=int, default=PASSO_GT, help="amostra: 1 quadro a cada PASSO")
    ap.add_argument("--deslocamento", type=int, default=DESLOCAMENTO_GT, help="amostra: k = DESLOCAMENTO + PASSO·n")
    ap.add_argument("--pasta", default=PASTA_GT, help="pasta dos CSVs de ground truth")
    a = ap.parse_args()
    video = nome_video(a.video)
    destino = caminho_gt(video, a.pasta)
    amostra = {"passo": a.passo, "deslocamento": a.deslocamento}

    if a.listar:
        n = contar_quadros(a.video)
        ks = amostra_k(video, n, **amostra)
        print(f"{video}: {n} quadros, {len(ks)} na amostra")
        for k, origem in ks:
            print(f"  k={k:4d}  {origem}")
        return

    if a.recalcular:
        gt = recalcular_derivadas(carregar_gt(destino), np.loadtxt(a.H))
        salvar_gt(gt.to_dict("records"), destino)
        print(f"{int(gt['visivel'].sum())} rótulos recalculados com {a.H} -> {destino}")
        return

    if a.revisar:
        gt = carregar_gt(destino)
        conferir_video(gt, contar_quadros(a.video), destino)
        suspeitas = suspeitas_frente(gt)
        destacar = {s["k_a"] for s in suspeitas} | {s["k_b"] for s in suspeitas}
        os.makedirs(PASTA_REVISAO, exist_ok=True)
        folha = os.path.join(PASTA_REVISAO, f"{video}_revisao.png")
        cv2.imwrite(folha, folha_revisao(a.video, gt, destacar=destacar))
        print(f"{len(gt)} quadros ({int(gt['visivel'].sum())} visíveis) -> {folha}")
        if suspeitas:
            print("Conferir frente/trás (em vermelho na folha; corrija com --refazer):")
            for s in suspeitas:
                print(f"  k={s['k_a']} e k={s['k_b']}: {s['motivo']}")
        else:
            print("Nenhuma suspeita de frente/trás trocadas.")
        return

    largura, zoom, lado = ajustar_a_tela(tamanho_tela())
    kw = {"largura_visao": a.largura or largura, "zoom": a.zoom or zoom,
          "lado_zoom": a.lado_zoom or lado}
    n = contar_quadros(a.video)
    gt = rotular_video(a.video, np.loadtxt(a.H), refazer=a.refazer, pasta=a.pasta,
                       amostra=amostra, n_quadros=n, **kw)
    falta = pendentes(video, n, set(gt["k"]) if len(gt) else set(), amostra=amostra)
    vis = int(gt["visivel"].sum()) if len(gt) else 0
    print(f"{len(gt)} quadros rotulados ({vis} visíveis) -> {destino}")
    print("faltam: " + (", ".join(str(k) for k, _ in falta) if falta else "nenhum"))
    if not falta:
        print(f"Confira com: python src/rotular_gt.py {a.video} --revisar")


if __name__ == "__main__":
    main()
