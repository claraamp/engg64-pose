# Análise de falhas: oclusão, borda e reflexo

Registro da tarefa "Analisar falhas (reflexos, oclusão, cruz, bordas) e ajustar parâmetros". Código em `src/analisar_falhas.py`; a contagem dos motivos de rejeição por vídeo foi para o `main.py`.

## Resumo

- Nos dois vídeos nenhum quadro falha (`docs/selecao.md`). Para ver como o pipeline falharia, as falhas foram provocadas em 207 quadros reais (1 a cada 5) e passadas pela `limpar_e_listar()` e pela `selecionar_marcador()`.
- **Borda:** o marcador que encosta na borda é sempre rejeitado, e a 10% da largura antes dela é sempre aceito com a pose intacta.
- **Oclusão:** a oclusão parcial nem sempre invalida o quadro. Até 30% do marcador coberto por um lado, ou 10% numa ponta, o quadro continua válido, com o centroide deslocado até 12 mm e 8 mm (θI até 1,5°). Daí em diante, o quadro cai por ρ ou por área. Um objeto que parte o marcador em dois invalida sempre o quadro.
- **Reflexo:** a margem do limiar 85 é pequena. Clarear o marcador 20% em direção ao branco ainda deixa 96% dos quadros válidos, mas com erro de até 12 mm e 8,4°; a 30%, o marcador some da máscara. Uma mancha central de reflexo é corrigida pelo preenchimento do contorno, mas a partir de 25% da área a solidez rejeita o quadro.
- **Parâmetros:** mantidos. Nenhuma falha aparece nos vídeos, então não há dado real para mudar um limiar. Os dois ajustes que a análise sugere estão no fim, para decisão do grupo.
- `main.py` agora imprime, por vídeo, os motivos de rejeição dos quadros inválidos (`inválidos: nenhum` nos dois vídeos).

## Como as falhas foram provocadas

Em cada quadro, o marcador é selecionado como no pipeline. A pose dele é a referência, e cada caso é comparado com ela: "erro do centroide" é a distância no piso (mm, pela H_L) e "erro de θI" é a diferença do eixo, módulo 180°. Para comparar, o erro típico entre o pipeline e o ground truth é de 1,7 px, ~1,9 mm (`docs/ground_truth.md`).

| Falha | Como | Níveis |
|---|---|---|
| Oclusão, ponta | apaga da máscara o que fica além de uma reta perpendicular ao eixo maior, numa ponta | 10% a 60% do marcador |
| Oclusão, lado | o mesmo com uma reta paralela ao eixo, num lado | 10% a 60% |
| Oclusão, faixa | apaga uma faixa perpendicular ao eixo no meio, que parte o marcador em dois | 10% a 60% |
| Borda | desloca a máscara até o marcador encostar na borda esquerda e passar dela | −10% (controle) a 50% da largura fora |
| Reflexo, soma | soma Δ aos três canais do marcador no quadro colorido, antes da segmentação | Δ = 30 a 120 |
| Reflexo, clareia | q + a·(255 − q) no marcador todo | a = 0,1 a 0,4 |
| Reflexo, mancha | o mesmo com a = 0,8 num disco no centro do marcador | 10% a 50% da área |

## Resultados

Saída de `python src/analisar_falhas.py` (207 quadros: 135 do video1 e 72 do video2). "Válidos" é a fração de quadros em que a seleção ainda aceita um marcador; os erros são só desses.

### Oclusão

| Oclusão | Coberto | Válidos | Rejeitados por | Erro do centroide (mm): mediana / máx | Erro de θI (°): mediana / máx |
|---|---|---|---|---|---|
| ponta | 10% | 100% | — | 7,4 / 7,8 | 0,4 / 1,5 |
| ponta | 20% | 5% | ρ (196) | 15,1 / 15,4 | 0,9 / 1,3 |
| ponta | 30% | 0% | ρ | — | — |
| ponta | ≥ 40% | 0% | área | — | — |
| lado | 10% | 100% | — | 3,8 / 4,0 | 0,4 / 0,9 |
| lado | 20% | 100% | — | 7,6 / 7,9 | 0,3 / 1,1 |
| lado | 30% | 100% | — | 11,3 / 11,9 | 0,3 / 1,1 |
| lado | ≥ 40% | 0% | área | — | — |
| faixa | ≥ 10% | 0% | área (os dois pedaços ficam abaixo de 1500 px) | — | — |

- Cobrir uma ponta encurta o marcador, e o ρ cai abaixo de 1,6 com 20% a 30% coberto. Cobrir um lado deixa o ρ alto, e só a área rejeita, a partir de 40%.
- Antes da rejeição, o quadro é aceito com o centroide deslocado. O deslocamento é o esperado para um centroide de área: metade do que foi coberto, ao longo do eixo. Chega a 12 mm (lado) e 15 mm (ponta), 6 a 8 vezes o erro típico. O θI quase não muda (≤ 1,5°).
- Logo, "marcador encoberto deixa o quadro inválido" só vale a partir de ~20% numa ponta ou ~40% num lado. Abaixo disso, a falha é uma pose aceita com erro de até ~15 mm.

### Borda

| Fora do quadro | Válidos | Rejeitados por | Erro do centroide (mm) |
|---|---|---|---|
| −10% (a ~7 px da borda) | 100% | — | 0,0 |
| 0% (encostado) | 0% | borda | — |
| 10%, 25%, 50% | 0% | borda | — |

- A regra da borda funciona como pensada: o marcador cortado nunca é aceito, e o marcador inteiro perto da borda não é rejeitado à toa.
- Ela é estrita: basta 1 px na borda. Com o marcador a 1 px dela, o fechamento 3×3 da `limpar()` já o estende até a borda, e o quadro cai; a 2 px, não. Nos vídeos, o mais perto que o marcador chega é 17 px (34 px em 3840 × 2160), no quadro 0 do video1, em que o robô está cortado na borda inferior.

### Reflexo

| Reflexo | Nível | Marcador retido: mediana / mín | Válidos | Rejeitados por | Erro do centroide (mm): mediana / máx | Erro de θI (°): mediana / máx |
|---|---|---|---|---|---|---|
| soma | Δ = 30 | 100% / 95% | 100% | — | 0,0 / 2,0 | 0,0 / 0,7 |
| soma | Δ = 60 | 99% / 75% | 94% | solidez (12) | 0,0 / 6,1 | 0,0 / 3,7 |
| soma | Δ = 90 | 95% / 52% | 69% | solidez (32), área (29), outros (3) | 0,4 / 7,5 | 0,2 / 6,3 |
| soma | Δ = 120 | 33% / 10% | 15% | marcador some (126), área (28), solidez (22) | 2,9 / 9,4 | 1,5 / 4,1 |
| clareia | a = 0,1 | 95% / 92% | 100% | — | 0,4 / 1,6 | 0,4 / 1,4 |
| clareia | a = 0,2 | 86% / 53% | 96% | área (8), retangularidade (1) | 1,1 / 12,1 | 0,8 / 8,4 |
| clareia | a = 0,3 | 5% / 0% | 13% | marcador some (149), área (32) | 3,1 / 6,4 | 2,7 / 7,5 |
| clareia | a = 0,4 | 0% | 0% | marcador some | — | — |
| mancha | 10% da área | 89% | 86% | solidez (28) | 0,0 / 0,0 | 0,0 / 0,0 |
| mancha | 25% | 74% | 0% | solidez | — | — |
| mancha | 50% | 52% | 0% | área | — | — |

- Somar brilho aos três canais não mexe em r − max(g, b) até o r saturar em 255. Por isso Δ = 30 não muda nada, e a falha só começa com Δ = 60, nos pixels mais claros do marcador.
- Clarear em direção ao branco multiplica r − max(g, b) por (1 − a). Com a mediana do marcador em 116 e o limiar em 85, o marcador começa a se desfazer com a ≈ 0,2 e some com a ≈ 0,3. É a margem pequena já registrada no `docs/segmentacao.md`. O pior caso aceito de toda a análise está aqui: com a = 0,2, um quadro passa com 12 mm e 8,4° de erro, porque o marcador perde a parte mais clara e o que sobra ainda tem a forma de retângulo.
- A mancha central abre um buraco no meio do marcador. Quando o quadro é aceito, o preenchimento pelo contorno externo fecha o buraco e a pose sai exata (erro 0,0). Mas a solidez e a área são medidas antes do preenchimento, então uma mancha de 25% já é rejeitada, embora a pose fosse sair certa.

## Exemplos

`results/falhas/exemplos_segmentacao.pdf` (figura de duas colunas, para o relatório): quadro RGB, máscara da `segmentar()` e marcador selecionado em três quadros de cada vídeo.

| Vídeo | k | O que mostra |
|---|---|---|
| video1 | 0 | robô cortado na borda inferior, marcador inteiro |
| video1 | 265 | o maior LED dos dois vídeos (33 px): está na máscara e não no selecionado |
| video1 | 674 | marcador no ponto mais perto da cruz do piso; a cruz não entra na máscara |
| video2 | 0 | início, robô perto da cruz |
| video2 | 100 | reflexo da lâmpada sobre o marcador (o quadro em que o HSV perde metade dele) |
| video2 | 307 | marcador no ponto mais perto da cruz no video2 |

## Ajustes de parâmetros

Os parâmetros ficam como estão: com eles, os 1035 quadros dos dois vídeos são válidos e não há seleção incorreta na amostra rotulada. A análise aponta dois ajustes possíveis, não aplicados, que pedem decisão do grupo porque mudam o pipeline:

1. **Medir área e solidez no componente preenchido.** Hoje elas são medidas antes do preenchimento dos buracos. Medidas depois, uma mancha de reflexo no meio do marcador deixaria de invalidar o quadro, e a pose sairia exata. Nos dois vídeos não muda nada, porque não há buraco depois da `limpar()`. Antes de aplicar, conferir que a cruz continua rejeitada no teste de estresse (`src/avaliar_selecao.py`).
2. **Baixar o limiar para 70.** Daria mais margem contra o reflexo: o marcador só se desfaria com a ≈ 0,4, e não 0,2. No teste de estresse com 70 (`docs/selecao.md`), a cruz entra na máscara em 798 quadros e é rejeitada em todos. Falta medir a pose contra o ground truth com 70 antes de decidir.

## Como reproduzir

```bash
python src/analisar_falhas.py                       # vídeos de data/, 1 quadro a cada 5 (~10 min)
python src/analisar_falhas.py data/video1.MP4 --passo 15
python src/analisar_falhas.py --so-figura           # só a figura de exemplos
```

Saídas em `results/falhas/`: `falhas.csv` (uma linha por quadro, falha e nível) e `exemplos_segmentacao.png`/`.pdf`.
