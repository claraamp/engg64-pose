# Ground truth manual

Registro da tarefa "Rotular ground truth manual de uma amostra de quadros dos 2 vídeos": o que é rotulado, em quais quadros e como. É a base para contar seleções incorretas (`avaliacao.selecoes_incorretas`) e medir o erro de posição e de ângulo. Código em `src/rotular_gt.py`; rótulos em `data/ground_truth/<video>_gt.csv`.

## O que se rotula

Em cada quadro da amostra, as duas pontas do eixo maior do marcador, a caixa vermelha retangular:

1. **Ponta da frente:** o meio do lado curto da caixa voltado para a **frente do robô**, o lado da **barra preta do sensor**. Nos dois vídeos, o robô anda com essa barra na frente: conferido no video1 (k = 100 e 400, indo para a direita e para a esquerda) e no video2 (k = 100), e medido em todos os quadros (o robô nunca anda de ré; ver "Conferir").
2. **Ponta de trás:** o meio do lado curto oposto.

Regras para os casos que não são óbvios:

- **Clique na borda de fora do vermelho**, na silhueta inteira, que é o que a máscara do pipeline pega. Perto das bordas da imagem, as laterais da caixa aparecem; elas entram.
- **Se uma das pontas não aparece**, seja por estar fora do quadro, encoberta ou cortada, aperte **n** (`visivel = 0`). Um centroide estimado a partir de uma ponta inventada não serve de referência.

Daí saem:

- **centroide** (uc, vc) = ponto médio das pontas. Para um retângulo, é exatamente o centro;
- **θI** = direção do eixo, em (−π/2, π/2], a mesma convenção do CSV;
- **(XW, YW)** do centroide e **ψ** (de trás para a frente) pela H_L. O ψ já vem **sem a ambiguidade de 180°**, porque a ordem dos cliques diz qual é a frente.

O rótulo não usa a segmentação nem nada do pipeline. Assim ele é independente do que vai ser avaliado.

O pipeline usa a mesma frente: sem `--psi-inicial`, o `main.py` chama `pose.orientar_pelo_movimento()`, que escolhe entre ψ e ψ + π pelo sentido em que o robô anda (ele nunca anda de ré nesses vídeos). Assim o ψ do pipeline e o do ground truth são comparáveis direto. Se o grupo um dia definir a frente ao contrário, o centroide e o θI não mudam, e o `psi_rad` de todas as linhas muda de π.

**Relação com o enunciado.** A etapa 5 pede "identificação inicial da frente + continuidade temporal". A `orientar_pelo_movimento()` faz a identificação da frente, em vez de um valor manual por vídeo. A continuidade continua com a `resolver_ambiguidade()`, que escolhe, quadro a quadro, entre ψ e ψ + π o mais próximo do anterior. A identificação é refeita só no começo de cada trecho, depois de mais de 15 quadros inválidos seguidos (`LACUNA_MAX_QUADROS`), porque aí a continuidade já não garante a frente. A decisão é uma votação ponderada: soma os cossenos de (direção do deslocamento − ψ) no trecho e soma π se a soma der negativa. Com `--psi-inicial`, o 1º trecho fica com a frente dada à mão e os trechos seguintes também vão pelo movimento. Num trecho com o robô parado (`invertido = None`), a frente fica a da continuidade através da lacuna, já com a correção do trecho anterior (`pose.frente_por_trecho`). A continuidade é medida pelo `src/metricas_graficos.py` (colunas de saltos de ψ > 90° e de frente trocada contra o ground truth).

**Nos dois vídeos, nenhum trecho foi invertido:** o ψ do primeiro quadro já sai com a frente certa, e a concordância com o movimento é de 100%. A inversão só é exercitada nos testes sintéticos (`tests/test_frente.py`).

## Amostra

| Vídeo | Sistemática (k = 15, 45, 75, …) | Casos difíceis | Total |
|---|---|---|---|
| video1 | 22 (15 a 645) | k = 0: robô cortado na borda inferior, marcador inteiro (`visivel` = 1) | 23 |
| video2 | 12 (15 a 345) | k = 0 e 359: robô parado em cima da cruz, com só um pedaço dela visível | 14 |

- **1 a cada 30 quadros** (~1 s), como pede o card.
- **Deslocamento de 15:** a ESCALA e o LIMIAR_VERMELHO foram escolhidos com quadros de k múltiplo de 10 (`escolher_escala.py` e `comparar_segmentacao.py`). Com k = 15 + 30n, nenhum quadro sistemático coincide com esses, e as métricas não são medidas nos mesmos quadros usados para ajustar.
- Os casos difíceis ficam marcados na coluna `origem`, para as métricas poderem separar a amostra sistemática (taxa de acerto representativa) dos casos escolhidos a dedo.
- O k é o do CSV: o índice que o OpenCV entrega, respeitando a lista de edição do MP4. A ferramenta lê o vídeo em ordem, sem seek, então o k do rótulo é o mesmo do pipeline.

### Tamanho da amostra

**Decisão:** rotular primeiro os 34 quadros sistemáticos do padrão (mais os 3 casos difíceis). Se sobrar tempo antes do rascunho do relatório (12/12), ampliar para 103 com `--passo 10 --deslocamento 5`: a ferramenta só pede os quadros novos, e os já rotulados continuam valendo.

Com 34 quadros sistemáticos, "0 seleções incorretas" só garante, com 95% de confiança, que a taxa real fica abaixo de 8,4%. O teto exato é 1 − 0,05^(1/n), com n o nº de quadros; a regra do três, 3/n, dá ~9%. Para um teto mais apertado:

| Amostra | Quadros sistemáticos | Teto com 0 erros (95%) | Tempo de cliques |
|---|---|---|---|
| `--passo 30 --deslocamento 15` (padrão) | 34 | 8,4% | ~10 min |
| `--passo 10 --deslocamento 5` | 103 (67 + 36) | 2,9% | ~30 min |

As duas amostras ficam fora dos quadros usados no ajuste (k termina em 5). Com passo 10, os 34 quadros do padrão também entram (15, 45, … terminam em 5), por isso dá para ampliar depois sem perder nada. Ao ampliar, passe `--passo 10 --deslocamento 5` em todas as chamadas (rotular, `--listar`); o `--revisar` confere o que estiver no CSV, seja qual for a amostra.

## Formato (`data/ground_truth/<video>_gt.csv`)

```
video,n_quadros_video,k,origem,visivel,u_frente_px,v_frente_px,u_tras_px,v_tras_px,uc_px,vc_px,thetaI_rad,XW_mm,YW_mm,psi_rad
```

- Coordenadas de imagem em px de **3840 × 2160**; mm e rad, como o CSV do pipeline. Mesmo separador, decimais e encoding.
- `n_quadros_video`: quantos quadros o OpenCV entrega do vídeo rotulado (675 e 360). A ferramenta recusa continuar ou revisar com um vídeo de outro tamanho (outro arquivo, recodificado), porque aí os k não batem.
- `origem`: `sistematica`, `caso_dificil` ou `extra` (quadro fora da amostra, pedido com `--refazer`).
- `visivel` = 0 quando o marcador não aparece inteiro: as outras colunas ficam vazias (NaN), nunca 0.
- Os cliques são o dado primário; centroide, θI, XW, YW e ψ são calculados a partir deles. A leitura confere que os cliques caem dentro da imagem e que o centroide é o ponto médio (pega edição à mão). Se a H mudar: `--recalcular`.
- Ler sempre com `rotular_gt.carregar_gt()`, que confere o formato.
- Os CSVs **vão para o git** (exceção no `.gitignore`): são dados feitos à mão e pequenos.

## Como rotular

Precisa de tela (janela do OpenCV): rodar na própria máquina, não no Colab. Da raiz do repositório:

```bash
python src/rotular_gt.py data/video1.MP4
python src/rotular_gt.py data/video2.MP4
```

Primeiro a ferramenta conta os quadros do vídeo (alguns segundos). Depois, para cada quadro:

1. **Visão geral** (quadro inteiro): olhe onde está a barra do sensor e clique perto do marcador.
2. **Zoom** (3×, sem interpolação: cada pixel do vídeo vira um bloco 3 × 3): clique na borda de fora do vermelho, no meio do lado curto da **frente** e depois no da **trás**. Aparecem uma seta de trás para a frente e o centroide.
3. **Enter** ou **Espaço** aceita. **r** refaz os cliques; **Esc** volta à visão geral.

Outras teclas: **n** quando o marcador não está inteiro visível (grava `visivel = 0`); **p** pula sem gravar (o quadro aparece de novo na próxima vez); **q**, ou fechar a janela, salva e sai. O título mostra o progresso (ex.: `3/23`). O CSV é gravado a cada quadro, então dá para parar e continuar: na próxima vez a ferramenta só pede os quadros que faltam. No fim, ela lista o que falta.

**Tamanho da janela:** no Windows, a visão geral e o zoom se ajustam à tela, já com a escala de exibição (125%, 150%): numa tela de 1366 × 768, o zoom passa a 2× e a visão geral a 1120 px. Para escolher à mão: `--largura`, `--zoom` e `--lado-zoom`.

**OneDrive:** a gravação vai para um arquivo temporário e só depois troca o CSV, tentando de novo por alguns segundos se o OneDrive estiver segurando o arquivo. Se mesmo assim não der, a ferramenta para, avisa e deixa o rótulo no `.tmp` ao lado. O CSV anterior nunca fica pela metade.

Para corrigir um quadro: `python src/rotular_gt.py data/video1.MP4 --refazer 345`. Para ver a lista da amostra: `--listar`.

### Primeiro uso: teste rápido

A janela nunca rodou num Windows de verdade, porque os testes automáticos simulam os cliques. Antes da rotulagem completa:

1. Rode no video2, rotule 2 ou 3 quadros e aperte **q**.
2. Rode de novo: ele deve começar pelo quadro seguinte (o título mostra o progresso).
3. Rode `--revisar` e abra a folha: as setas devem estar sobre o marcador, apontando para a barra do sensor.

Se algo estiver estranho (janela cortada, clique fora do lugar, tecla sem efeito), apague `data/ground_truth/video2_gt.csv` e avise antes de continuar.

## Conferir

```bash
python src/rotular_gt.py data/video1.MP4 --revisar
```

Gera `results/ground_truth/video1_revisao.png`: um recorte de 400 × 400 px por quadro, com a ponta da frente (verde), a de trás (azul), a seta e o centroide (amarelo). Também lista no terminal os pares de quadros com **suspeita de frente e trás trocadas**, que aparecem na folha com borda vermelha e "CONFERIR".

Para achar as trocas, a ferramenta usa o que foi medido com o pipeline em todos os quadros dos dois vídeos:
- em 1 s, o robô gira no máximo 58° (video1) e 32° (video2);
- ele está sempre andando (330 a 365 mm por segundo);
- ele nunca anda de ré: a direção do deslocamento fica a menos de 60° do eixo em 97–100% do tempo e nunca a mais de 120°.

Daí as duas regras:
- **Salto de ψ:** se o ψ muda mais de 120° entre rótulos vizinhos, um dos dois está trocado.
- **Sentido do movimento:** se o ψ médio aponta a mais de 90° do deslocamento entre eles, os dois estão trocados (ou o robô andou de ré, o que nesses vídeos não acontece).

Validação numa rotulagem simulada nos vídeos reais: com a frente certa, nenhuma suspeita; com 3 quadros trocados de propósito em cada vídeo, os 6 foram marcados, junto com os vizinhos, porque a regra compara pares; com a frente invertida em tudo, todos os pares foram marcados.

Mesmo sem suspeitas, vale passar o olho na folha: a seta deve apontar para a barra do sensor em todos os quadros.

## Precisão e limitações

- **A ferramenta não introduz erro:** cliques simulados nas pontas de um marcador conhecido voltaram com erro de 10⁻¹³ px nos 37 quadros. O erro do ground truth é o da mão de quem clica. A ~1 px do vídeo por clique, o centroide fica a ~1 px (~1 mm) e o ângulo a ~0,5° (eixo de ~130 px). Isso fica bem abaixo da tolerância de 20 px do `selecoes_incorretas`.
- **O (XW, YW) é a posição do marcador, tratado como se estivesse no plano do piso.** O robô é um Clearpath Husky A200 (990 × 670 × 390 mm segundo o fabricante), e o marcador é uma caixa sobre a tampa, a uma altura z ≥ 390 mm que não medimos. O enunciado dá a H_L do plano do piso (Z = 0), e a equipe decidiu desconsiderar essa altura, tratando o marcador como se estivesse no plano da cruz. O que isso implica:
  - **ψ e forma da trajetória não mudam.** Com a câmera olhando para baixo, ignorar z equivale a ampliar todas as posições por h / (h − z) em torno do ponto sob a câmera (h = 2400 mm), que fica perto da cruz. Uma ampliação uniforme preserva ângulos.
  - **Posições e distâncias saem ampliadas por esse fator.** Com z = 390 mm, a ampliação é de ~19%: o erro r · z / (h − z) chega a ~190 mm a 1 m do ponto sob a câmera. Quanto maior z, maior o efeito.
  - **A comparação com o ground truth não é afetada.** Os dois levam quase o mesmo ponto da imagem pela mesma H_L, então a diferença entre eles continua medindo o erro do pipeline (em mm ampliados pelo mesmo fator).
  - **O que não se pode afirmar é a posição absoluta do robô no piso.** Se z for medido, dá para corrigir o pipeline e o ground truth, multiplicando o vetor a partir do ponto sob a câmera por (h − z) / h.

### Viés no θI (revisão da Júlia no #9)

Comparando o θI do pipeline com o do ground truth nos 37 quadros, o pipeline fica quase sempre do mesmo lado: em média −1,18° (desvio-padrão 1,61°). Por vídeo: −1,53° no video1 (abaixo em 20 de 23 quadros) e −0,60° no video2 (11 de 14). Erro de clique aleatório se espalharia para os dois lados. A investigação, com o pipeline em 3840 × 2160, a `limpar()` e o maior componente:

- **Não é a elipse.** O retângulo mínimo da mesma silhueta (`cv2.minAreaRect`) tem quase o mesmo viés (−1,25° no video1). Entre elipse e retângulo, a diferença é de só ~0,3°.
- **Os dois cliques se deslocam por igual, para lados opostos.** Em relação ao eixo da silhueta, o clique da frente cai, em média, 1,1 px à direita (olhando de trás para a frente) e o de trás 1,1 px à esquerda. Isso é um giro de ~1° do eixo clicado, sempre no mesmo sentido em relação ao robô. A correlação com a posição na imagem é fraca (|r| ≤ 0,4), o que não favorece perspectiva. Ao longo do eixo, os cliques caem ~1,8 px além das pontas da silhueta, nas duas pontas por igual: isso alonga o eixo e não mexe no centroide.
- **A silhueta não é um retângulo.** O lado curto da frente fica inclinado +2,1° em média em relação à perpendicular do eixo (o de trás, −0,1°), e os lados longos fazem −0,6° entre si. Nos recortes ampliados, a ponta da frente da caixa é irregular, com fios encostando nos cantos. Com um contorno assim, "o eixo da silhueta" (elipse ou retângulo) e "o eixo que liga o meio dos lados curtos" (o que se clica) são definições diferentes de orientação, e diferem em ~1°.

**Consequência para as métricas:** o centroide não é afetado, porque os deslocamentos se cancelam (1,7 px em mediana). Para o θI, reportar o erro separado em **viés** (média com sinal, ~−1,2°) e **dispersão** (desvio-padrão ~1,6°; |erro − viés| ≤ 4,0°), e tratar ~1° como a incerteza da própria definição de orientação de um marcador que não é um retângulo perfeito. O ψ herda o mesmo viés com o sinal trocado (ψ ≈ −90° − θI): pipeline − ground truth dá +1,18° em média, com desvio-padrão de 1,62°. Não vale "corrigir" um dos dois: nenhum é o verdadeiro.

## Pendências

- `avaliacao.selecoes_incorretas(df, ground_truth)`, comparando o `uc_px`/`vc_px` do CSV com o do ground truth nos k em comum (card "Scripts de métricas e gráficos"). Para o θI, comparar a diferença módulo π e reportar viés e dispersão (ver "Viés no θI").
