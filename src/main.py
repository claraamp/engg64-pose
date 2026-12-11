"""Pipeline completo: vídeo -> CSV de pose por quadro.

Uso:
    python src/main.py data/video1.MP4 --H data/H.txt [--max-quadros 300]

Integração: Clara (com Júlia). Marco 1 em 01/12.
"""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter

import cv2
import numpy as np

import avaliacao
import io_csv
import pose
import segmentacao
from convencoes import ESCALA, caminho_csv, fps_medido


def processar(caminho_video: str, H: np.ndarray, max_quadros: int | None = None,
              psi_inicial: float | None = None):
    video = os.path.splitext(os.path.basename(caminho_video))[0]
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        raise FileNotFoundError(caminho_video)
    fps_cabecalho = cap.get(cv2.CAP_PROP_FPS)

    linhas, estado, psi_ant, tempos = [], None, None, []
    motivos = Counter()   # por que cada quadro inválido foi rejeitado (segmentacao.MOTIVOS_REJEICAO)
    t_primeiro_ms = t_ultimo_ms = 0.0
    k = 0
    while max_quadros is None or k < max_quadros:
        ok, quadro = cap.read()
        if not ok:
            break
        t_ultimo_ms = cap.get(cv2.CAP_PROP_POS_MSEC)  # timestamp do quadro recém-lido
        if k == 0:
            t_primeiro_ms = t_ultimo_ms
        t0 = time.perf_counter()
        # t_s fica NaN até o fps medido ser calculado, depois do loop: não usar
        # linha["t_s"] aqui dentro (o fps do cabeçalho erraria até 17 ms)
        linha = io_csv.nova_linha(video, k, np.nan)

        reduzido = segmentacao.reduzir(quadro, ESCALA)
        # limpar_e_listar: a limpeza e a lista de componentes com um único
        # cálculo de componentes conexos, que a seleção reaproveita
        limpa, rotulos, lista = segmentacao.limpar_e_listar(segmentacao.segmentar(reduzido))
        marcador, estado = segmentacao.selecionar_marcador(limpa, estado, (rotulos, lista))

        if marcador is not None:
            uc, vc, thI = pose.pose_imagem(marcador)
            X, Y, psi = pose.pose_mundo(uc, vc, thI, H)
            psi = pose.resolver_ambiguidade(psi, psi_ant, psi_inicial)
            psi_ant = psi
            linha.update(valido=1, uc_px=uc, vc_px=vc, thetaI_rad=thI,
                         XW_mm=X, YW_mm=Y, psi_rad=psi)
        else:
            motivos[(estado or {}).get("motivo") or "sem_componente"] += 1

        tempos.append(time.perf_counter() - t0)
        linhas.append(linha)
        k += 1
    cap.release()

    # t_s = k / fps com o fps medido pelos timestamps, não o CAP_PROP_FPS
    # (no video1 o cabeçalho dá 29,992; a taxa real é 30000/1001).
    fps = fps_medido(len(linhas), t_primeiro_ms, t_ultimo_ms, fps_cabecalho)
    for linha in linhas:
        linha["t_s"] = linha["k"] / fps

    # Frente (etapa 5: "identificação inicial da frente + continuidade
    # temporal"). No laço acima, a continuidade já escolheu entre ψ e ψ + π
    # quadro a quadro. Aqui, a frente de cada trecho (quadros válidos separados
    # por lacunas de mais de pose.LACUNA_MAX_QUADROS) é decidida pelo sentido
    # do movimento: o robô nunca anda de ré nos vídeos. Com --psi-inicial, o
    # 1º trecho fica com a frente dada à mão e os seguintes vão pelo movimento,
    # porque na lacuna o robô pode ter girado e a continuidade não vale mais.
    col = {c: np.array([l[c] for l in linhas], dtype=float) for c in ("k", "XW_mm", "YW_mm", "psi_rad")}
    psi_novo, trechos = pose.frente_por_trecho(col["k"], col["XW_mm"], col["YW_mm"], col["psi_rad"],
                                               psi_inicial_dado=psi_inicial is not None)
    for linha, p in zip(linhas, psi_novo):
        if linha["valido"]:
            linha["psi_rad"] = float(p)
    for i, t in enumerate(trechos):
        if t["fonte"] == "continuidade":
            if i == 0:
                print(f"  aviso: k={t['k_inicio']}–{t['k_fim']}: robô quase parado, frente não decidida "
                      "(use --psi-inicial)")
            else:
                print(f"  aviso: k={t['k_inicio']}–{t['k_fim']}: robô quase parado depois de uma lacuna; "
                      "frente mantida pela continuidade com o trecho anterior")
    print(f"  frente: {resumo_trechos(trechos)}")
    print(f"  inválidos: {resumo_motivos(motivos)}")

    df = io_csv.salvar(linhas, caminho_csv(video))
    # tempo de processamento por quadro (sem a decodificação do vídeo), ao lado
    # do CSV: o formato do CSV de pose é o do enunciado e não ganha coluna
    avaliacao.salvar_tempos(tempos, os.path.join(os.path.dirname(caminho_csv(video)), f"{video}_tempos.csv"),
                            k=[l["k"] for l in linhas])
    print(f"{video}: {len(df)} quadros, {df['valido'].mean():.1%} válidos, "
          f"{1000 * np.mean(tempos):.1f} ms/quadro -> {caminho_csv(video)}")
    return df


def resumo_motivos(motivos: Counter) -> str:
    """Uma linha com os motivos de rejeição dos quadros inválidos, ex.: "area: 3, borda: 1"."""
    if not motivos:
        return "nenhum"
    return ", ".join(f"{m}: {n}" for m, n in motivos.most_common())


def resumo_trechos(trechos: list[dict]) -> str:
    """Uma linha para o log e o relatório, ex.: "1 trecho (movimento: 1)"."""
    if not trechos:
        return "nenhum trecho válido"
    fontes = {}
    for t in trechos:
        fontes[t["fonte"]] = fontes.get(t["fonte"], 0) + 1
    partes = ", ".join(f"{f}: {n}" for f, n in fontes.items())
    return f"{len(trechos)} trecho{'s' if len(trechos) > 1 else ''} ({partes})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--H", default="data/H.txt", help="matriz 3×3 mundo(mm) -> imagem(px)")
    ap.add_argument("--max-quadros", type=int, default=None)
    ap.add_argument("--psi-inicial", type=float, default=None,
                    help="frente do robô no 1º quadro (rad), vale para o 1º trecho; sem ele, e nos trechos depois de lacunas longas, a frente sai do sentido do movimento")
    a = ap.parse_args()
    processar(a.video, np.loadtxt(a.H), a.max_quadros, a.psi_inicial)
