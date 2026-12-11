# ENGG64 — Estimação da pose de um robô móvel

Projeto final de Visão Computacional (ENGG64, UFBA, 2026.2). A partir de vídeos 4K de uma câmera fixa, o pipeline segmenta o marcador vermelho do robô, estima centroide e orientação na imagem e, pela homografia do plano do chão, obtém a pose (XW, YW, ψ) do robô no mundo.

## Integrantes

- Amanda Bastos de Melo Correia
- Júlia Teixeira Gonçalves
- Maria Clara Andrade Magalhães

## Estrutura

```
src/
  convencoes.py    contrato: eixos, escala, unidades, colunas do CSV
  io_csv.py        salvar/carregar o CSV checando o contrato
  segmentacao.py   etapas 1–3 (Júlia)
  pose.py          etapas 4–5 (Clara)
  overlay.py       sobreposição da etapa 4: contorno, elipse, eixos, centroide (Clara)
  testar_momentos.py  etapa 4 com máscara feita à mão ou sintética -> results/momentos_teste.png
  conferir_homografia.py  confere a H_L: grade do piso (mm) sobre um quadro -> results/homografia_<video>_k<k>.jpg
  main.py          pipeline: vídeo -> CSV (Clara, com Júlia)
  avaliacao.py     métricas (Amanda)
  rotular_gt.py    ground truth manual do marcador numa amostra de quadros (Amanda)
  graficos.py      figuras do relatório (Amanda)
  csv_ficticio.py  CSV, tempos e ground truth de mentira no formato certo, para testar métricas e gráficos
  metricas_graficos.py  métricas e figuras de cada vídeo: tabela do relatório + results/figuras/ (Amanda)
  inspecionar_videos.py  metadados dos vídeos (fps, quadros, resolução) e quadros de amostra
  escolher_escala.py  medição que justifica a ESCALA (desvio da pose e tempo por escala)
  comparar_segmentacao.py  compara as segmentações e justifica o LIMIAR_VERMELHO
  avaliar_selecao.py  mede a seleção do marcador: válidos, ground truth e cruz na máscara
  avaliar_morfologia.py  mede a limpeza morfológica e a forma dos componentes
tests/             testes das convenções (pytest)
docs/              registro dos resultados e das escolhas (escala, segmentação, morfologia, seleção, ground truth, métricas)
notebooks/         notebook para rodar no Colab
data/              vídeos, H.txt e ground_truth/ (só os vídeos ficam fora do git)
results/           CSVs, .mat, figuras e vídeos gerados (fora do git)
report/            figuras finais para o relatório (o texto fica no Overleaf)
```

As convenções estão em [CONVENCOES.md](CONVENCOES.md). Leia antes de mexer no código.

## Dependências e ambiente

- Python 3 (testado com 3.13 e 3.14). Os tempos do relatório foram medidos com Python 3.14.4 no Linux (i7-13650HX, 30 GiB).
- Bibliotecas em [requirements.txt](requirements.txt): `numpy`, `opencv-python`, `pandas`, `matplotlib`, `scipy` (grava o `.mat`) e `pytest`.
- Não precisa de GPU. `src/rotular_gt.py` abre janelas do OpenCV, então precisa de tela (não roda no Colab).

## Instalação

```bash
git clone https://github.com/clube-da-luluzinha/engg64-pose.git
cd engg64-pose
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                           # deve passar tudo
```

Todos os comandos abaixo partem da raiz do repositório, com o `.venv` ativado.

No Colab, use [notebooks/rodar_no_colab.ipynb](notebooks/rodar_no_colab.ipynb): ele clona o repo, instala as dependências e roda os mesmos scripts, lendo os vídeos do Drive.

## Execução

1. Baixe os 2 vídeos do Moodle da disciplina para `data/`. Para conferir fps, nº de quadros e resolução e salvar quadros de amostra em `results/amostras/`: `python src/inspecionar_videos.py`.
2. A homografia H_L do enunciado (Eq. 3) já está em `data/H.txt`. Para conferi-la sobre um quadro: `python src/conferir_homografia.py data/video1.MP4 --k 0`. A grade do piso (a cada 500 mm) e os eixos +XW e +YW saem em `results/homografia_video1_k0.jpg`.
3. Rode:

```bash
python src/main.py data/video1.MP4 --H data/H.txt
python src/main.py data/video2.MP4 --H data/H.txt
```

Opções de `main.py`: `--H` (padrão `data/H.txt`), `--max-quadros N` para um teste rápido só com os N primeiros quadros, e `--psi-inicial` (rad) para fixar a frente do robô no 1º quadro; sem ele, a frente sai do sentido do movimento.

Use o nome do arquivo exatamente como está em `data/`: os vídeos vêm com extensão `.MP4` maiúscula, e no Linux e no Colab `video1.mp4` não encontra `video1.MP4`.

Saídas em `results/`: `<video>_pose.csv` (pose por quadro, colunas em [CONVENCOES.md](CONVENCOES.md)) e `<video>_tempos.csv` (tempo de processamento por quadro).

4. Métricas e figuras dos dois vídeos:

```bash
python src/metricas_graficos.py video1 video2
```

Tabela em Markdown na tela e em `results/metricas.csv`, figuras em `results/figuras/`; definições em [docs/metricas.md](docs/metricas.md). Use `--sem-figuras` para só a tabela. Para testar sem o pipeline: `python src/csv_ficticio.py` e depois `python src/metricas_graficos.py ficticio`.

Ground truth manual (precisa de tela, não roda no Colab): `python src/rotular_gt.py data/video1.MP4`. Clique perto do marcador e, no zoom, na ponta da frente (lado da barra do sensor) e na de trás. Para conferir: `--revisar`. Protocolo em [docs/ground_truth.md](docs/ground_truth.md).

Para testar a etapa 4 sem a segmentação: `python src/testar_momentos.py --angulo 30` (retângulo sintético) ou `python src/testar_momentos.py --mascara minha_mascara.png` (máscara desenhada à mão, 16:9 e de preferência no tamanho do quadro reduzido, marcador claro sobre fundo escuro). Rode da raiz do repositório: a figura vai para `results/`, que está no `.gitignore`.

## Entrega

Relatório (IEEEconf, até 6 páginas), código, este README, dois vídeos com sobreposição e os arquivos de resultados, num único .zip.
