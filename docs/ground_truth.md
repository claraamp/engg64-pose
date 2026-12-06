# Ground truth manual

Registro da tarefa "Rotular ground truth manual de uma amostra de quadros dos 2 vídeos": o que é rotulado, em quais quadros e como. É a base para contar seleções incorretas (`avaliacao.selecoes_incorretas`) e medir o erro de posição e de ângulo. Código em `src/rotular_gt.py`; rótulos em `data/ground_truth/<video>_gt.csv`.

## O que se rotula

Em cada quadro da amostra, as duas pontas do eixo maior do marcador, a caixa vermelha retangular:

1. **Ponta da frente:** o meio do lado curto da caixa voltado para a **frente do robô**, o lado da **barra preta do sensor**. Nos dois vídeos, o robô anda com essa barra na frente: conferido no video1 (k = 100 e 400, indo para a direita e para a esquerda) e no video2 (k = 100). O para-choque com os painéis amarelos e o LED vermelho fica atrás.
2. **Ponta de trás:** o meio do lado curto oposto.

Daí saem:

- **centroide** (uc, vc) = ponto médio das pontas. Para um retângulo, é exatamente o centro;
- **θI** = direção do eixo, em (−π/2, π/2], a mesma convenção do CSV;
- **(XW, YW)** do centroide e **ψ** (de trás para a frente) pela H_L. O ψ já vem **sem a ambiguidade de 180°**, porque a ordem dos cliques diz qual é a frente.

O rótulo não usa a segmentação nem nada do pipeline. Assim ele é independente do que vai ser avaliado.

A frente aqui precisa ser a mesma do `psi_inicial` da `pose.resolver_ambiguidade` (Clara). Se o grupo definir a frente ao contrário, o centroide e o θI não mudam, mas o `psi_rad` de todas as linhas muda de π.

## Amostra

| Vídeo | Sistemática (k = 15, 45, 75, …) | Casos difíceis | Total |
|---|---|---|---|
| video1 | 22 (15 a 645) | k = 0: robô cortado na borda inferior | 23 |
| video2 | 12 (15 a 345) | k = 0 e 359: robô parado em cima da cruz, com só um pedaço dela visível | 14 |

- **1 a cada 30 quadros** (~1 s), como pede o card.
- **Deslocamento de 15:** a ESCALA e o LIMIAR_VERMELHO foram escolhidos com quadros de k múltiplo de 10 (`escolher_escala.py` e `comparar_segmentacao.py`). Com k = 15 + 30n, nenhum quadro sistemático coincide com esses, e as métricas não são medidas nos mesmos quadros usados para ajustar.
- Os casos difíceis ficam marcados na coluna `origem`, para as métricas poderem separar a amostra sistemática (taxa de acerto representativa) dos casos escolhidos a dedo.
- O k é o do CSV: o índice que o OpenCV entrega, respeitando a lista de edição do MP4. A ferramenta lê o vídeo em ordem, sem seek, então o k do rótulo é o mesmo do pipeline.

## Formato (`data/ground_truth/<video>_gt.csv`)

```
video,k,origem,visivel,u_frente_px,v_frente_px,u_tras_px,v_tras_px,uc_px,vc_px,thetaI_rad,XW_mm,YW_mm,psi_rad
```

- Coordenadas de imagem em px de **3840 × 2160**; mm e rad, como o CSV do pipeline. Mesmo separador, decimais e encoding.
- `origem`: `sistematica`, `caso_dificil` ou `extra` (quadro fora da amostra, pedido com `--refazer`).
- `visivel` = 0 quando o marcador não aparece: as outras colunas ficam vazias (NaN), nunca 0.
- Ler sempre com `rotular_gt.carregar_gt()`, que confere o formato.
- Os CSVs **vão para o git** (exceção no `.gitignore`): são dados feitos à mão e pequenos.

## Como rotular

Precisa de tela (janela do OpenCV): rodar na própria máquina, não no Colab. Da raiz do repositório:

```bash
python src/rotular_gt.py data/video1.MP4
python src/rotular_gt.py data/video2.MP4
```

1. **Visão geral** (quadro inteiro): olhe onde está a barra do sensor e clique perto do marcador.
2. **Zoom** (3×, sem interpolação: cada pixel do vídeo vira um bloco 3 × 3): clique no meio do lado curto da **frente** e depois no da **trás**. Aparecem uma seta de trás para a frente e o centroide.
3. **Enter** ou **Espaço** aceita. **r** refaz os cliques; **Esc** volta à visão geral.

Outras teclas: **n** quando o marcador não está visível (grava `visivel = 0`); **p** pula sem gravar (o quadro aparece de novo na próxima vez); **q**, ou fechar a janela, salva e sai. O CSV é gravado a cada quadro, então dá para parar e continuar: na próxima vez a ferramenta só pede os quadros que faltam.

Se a tela for pequena: `--largura 960` reduz a visão geral (o zoom tem 720 × 748 px).

Para corrigir um quadro: `python src/rotular_gt.py data/video1.MP4 --refazer 345`. Para ver a lista da amostra: `--listar`.

## Conferir

```bash
python src/rotular_gt.py data/video1.MP4 --revisar
```

Gera `results/ground_truth/video1_revisao.png`: um recorte de 400 × 400 px por quadro, com a ponta da frente (verde), a de trás (azul), a seta e o centroide (amarelo). Conferir sobretudo se **a seta aponta para a barra do sensor** em todos os quadros. Um clique trocado inverte o ψ daquele quadro, e o erro não aparece no centroide.

## Precisão esperada

A ferramenta não introduz erro: num teste, os cliques simulados nas pontas de um marcador conhecido voltaram com erro de 10⁻¹³ px nos 37 quadros. O erro do ground truth é o da mão de quem clica. A ~1 px do vídeo por clique, o centroide fica a ~1 px (~1 mm) e o ângulo a ~0,5° (eixo de ~130 px). Isso fica bem abaixo da tolerância de 20 px do `selecoes_incorretas`.

## Pendências

- `avaliacao.selecoes_incorretas(df, ground_truth)`: comparar o `uc_px`/`vc_px` do CSV com o do ground truth nos k em comum (card "Scripts de métricas e gráficos").
- Combinar com a Clara que a frente usada aqui é a mesma do `psi_inicial`.
