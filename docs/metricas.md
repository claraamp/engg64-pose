# Métricas e figuras

Registro da tarefa "Scripts de métricas e gráficos com dados fictícios no formato do CSV" (etapa 6). Código em `src/avaliacao.py` (métricas), `src/graficos.py` (figuras) e `src/metricas_graficos.py` (junta tudo por vídeo). Os dados de teste saem do `src/csv_ficticio.py`.

```bash
python src/csv_ficticio.py                    # results/ficticio_pose.csv, ficticio_tempos.csv, ficticio_gt.csv
python src/metricas_graficos.py ficticio
python src/metricas_graficos.py video1 video2  # depois do main.py
```

O script imprime a tabela em Markdown (com uma linha "todos" quando há mais de um vídeo), lista os quadros com seleção incorreta ou falso positivo, grava a tabela completa em `results/metricas.csv` e as figuras em `results/figuras/<video>_<figura>.png` e `.pdf`. O PDF é o que vai para o Overleaf, porque é vetorial.

## Métricas

| Métrica | Definição | Função |
|---|---|---|
| Taxa de válidos | Fração dos quadros com `valido` = 1. | `taxa_validos` |
| Lacunas | Sequências de quadros inválidos. A maior, em quadros, vai na tabela. Uma lacuna com mais de 15 quadros (`pose.LACUNA_MAX_QUADROS`) separa trechos. | `lacunas` |
| Seleções incorretas | Quadros com o marcador visível no ground truth e válidos no pipeline, mas com o centroide a mais de 20 px do clicado (`TOL_SELECAO_PX`). Conta todos os quadros rotulados, inclusive os casos difíceis. | `selecoes_incorretas` |
| Amostra sistemática | Quadros da amostra sistemática (`origem` = `sistematica`) com o marcador visível no ground truth e válidos no pipeline, isto é, seleções corretas + incorretas. É o n da taxa máxima. | `resumo` |
| Taxa máx. (95%) | Limite superior unilateral de Clopper–Pearson da taxa de seleções incorretas, calculado sobre a amostra sistemática. Com 0 erros, é 1 − 0,05^(1/n). | `limite_superior_taxa` |
| Perdidos | Marcador visível no ground truth, quadro inválido no pipeline. | `comparar_com_gt` |
| Falsos positivos | Marcador cortado ou encoberto no ground truth (`visivel` = 0), mas o pipeline aceitou um componente. | `comparar_com_gt` |
| Erro do centroide | Distância (px) entre o centroide do pipeline e o clicado, só nas seleções corretas. Mede a precisão quando o marcador certo foi escolhido. | `comparar_com_gt` |
| Erro de ψ | \|ψ − ψ_GT\| em graus, também só nas seleções corretas: mediana, máximo e quadros com a frente trocada (> 90°). Num quadro em que o pipeline pegou a cruz, o erro de ψ não diz nada sobre a orientação. | `comparar_com_gt` |
| Saltos de ψ | \|Δψ\| > 90° entre quadros válidos vizinhos do mesmo trecho: frente trocada no meio do trecho. Esperado: nenhum. | `saltos_psi` (Clara, #12) |
| Tempo por quadro | Média, mediana, p95 e máximo em ms, e quadros/s, do processamento sem a decodificação do vídeo. A média é a métrica pedida. A mediana e o p95 mostram se ela é puxada por poucos quadros lentos: o 1º quadro paga a inicialização. | `tempo_por_quadro` |

**Por que 20 px.** São ~22 mm no piso: ~10× a diferença típica entre pipeline e ground truth (1,7 px em mediana, `docs/ground_truth.md`) e bem menos que o eixo maior do marcador (~130 px). Um centroide mais longe que isso não é ruído da segmentação: é outro objeto (a cruz do piso, um reflexo) ou só um pedaço do marcador.

**Por que a taxa máxima.** O ground truth é uma amostra. "0 seleções incorretas em 34" não quer dizer taxa zero; quer dizer que, com 95% de confiança, a taxa fica abaixo de 8,4%. É esse número que o relatório pode afirmar. Três cuidados na conta:
- Só entram os quadros sistemáticos (k = 15 + 30n). Os casos difíceis foram escolhidos a dedo, e o limite só vale para uma amostra sem escolha. Eles continuam na contagem de seleções incorretas.
- O n é o da amostra, ou seja, só seleções corretas + incorretas. Um quadro perdido ou com o marcador cortado não testa a seleção. Por isso os 8,4% valem com 34 quadros na amostra; se algum for perdido, o n cai e o limite sobe.
- Por vídeo, a amostra é pequena (22 e 12 quadros: 12,7% e 22,1%). O número do relatório é o da linha "todos" (`avaliacao.resumo_geral`), que soma os dois vídeos antes da conta: 34 quadros, 8,4%.

**Tempo por quadro.** O `main.py` grava `results/<video>_tempos.csv` (`k,tempo_s`) ao lado do CSV de pose, que não ganha coluna porque o formato dele é o combinado. O tempo cobre da redução da imagem à pose no mundo; a leitura do quadro (decodificação do vídeo 4K) fica de fora, porque depende do codec e não do método. Sem o arquivo, o script deixa as colunas de tempo vazias.

## Figuras

| Figura | O que mostra |
|---|---|
| `temporais_imagem` | uc, vc (px) e θI (graus) contra o tempo. θI é um eixo em (−90°, 90°], então a linha é interrompida na passagem por ±90°, que não é um giro. |
| `temporais_mundo` | XW, YW (mm) e ψ desenrolado (graus, `psi_continuo_graus`) contra o tempo. O ψ do ground truth é posto no mesmo múltiplo de 360° da curva. |
| `trajetoria` | Vista de cima orientada como na imagem: horizontal = YW, com +YW para a esquerda; vertical = XW, para cima. Setas de ψ a cada 30 quadros válidos (~1 s); círculo no início, quadrado no fim e + na origem (cruz do piso). |
| `validade` | Faixa de quadros válidos ao longo do tempo. As lacunas que separam trechos ficam sombreadas, com o número de quadros, e o título traz a taxa. |

Em todas, o ground truth (quando existe) aparece como anéis laranja, e o pipeline como linha azul. A forma do marcador também distingue as duas séries, então a figura se lê em P&B. As linhas ligam os quadros válidos dentro de um trecho e são interrompidas entre trechos, então inválidos isolados não picotam a curva. O tamanho é de uma coluna do IEEEconf (3,5 pol), com fonte de 8 pt.

## Dados fictícios

O `csv_ficticio.py` gera um "8" no piso (~8,5 m por volta, ~0,35 m/s, sempre para a frente) e leva a trajetória para a imagem pela H_L real. Os defeitos são postos de propósito, para cada métrica ter o que achar:

| Defeito | Onde | O que a métrica deve dar |
|---|---|---|
| Inválidos soltos (3%) e uma lacuna de 31 quadros (k = 400–430) | `TAXA_INVALIDOS`, `LACUNA` | 2 trechos; maior lacuna ≥ 31 |
| O pipeline pega a cruz do piso em k = 195, 250 e 615 | `QUADROS_CRUZ` | 2 seleções incorretas: 195 e 615 estão na amostra (15 + 30n); 250 não, e o ground truth não vê |
| Marcador cortado no ground truth em k = 15, mas válido no pipeline | `QUADRO_CORTADO` | 1 falso positivo |
| Ruído do centroide (1,5 px) e viés do θI (−1,2°, desvio de 1,6°) | da ordem dos medidos nos vídeos | erro do centroide ~2 px; erro de ψ ~1° |
| Tempo lognormal em torno de 30 ms, com o 1º quadro 4× mais lento | `TEMPO_MEDIO_S` | média ~30 ms; máximo bem acima do p95 |

Resultado (`python src/metricas_graficos.py ficticio`):

| Vídeo | Quadros | Válidos | Trechos | Maior lacuna (q.) | Saltos ψ > 90° | Seleções incorretas | Amostra sistemática | Taxa máx. (95%) | Perdidos | Falsos positivos | Erro centroide, mediana (px) | Erro ψ, mediana (°) | Frente trocada | Tempo médio (ms/quadro) | Tempo p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ficticio | 900 | 93,7% | 2 | 31 | 0 | 2 | 28 | 20,8% | 0 | 1 | 1,8 | 0,9 | 0 | 30,3 | 38,4 |

O caso de k = 250 mostra o limite da amostra: um erro fora dos quadros rotulados não entra na contagem. Por isso o relatório deve dar a taxa máxima, e não só o número de erros. Na figura, as três seleções da cruz aparecem como picos em direção à origem.

Os testes (`tests/test_metricas.py`) conferem cada linha dessa tabela de defeitos, além das funções isoladas com casos feitos à mão.

## Resultados nos vídeos

`python src/main.py` nos dois vídeos e depois `python src/metricas_graficos.py video1 video2`:

| Vídeo | Quadros | Válidos | Trechos | Maior lacuna (q.) | Saltos ψ > 90° | Seleções incorretas | Amostra sistemática | Taxa máx. (95%) | Perdidos | Falsos positivos | Erro centroide, mediana (px) | Erro ψ, mediana (°) | Frente trocada | Tempo médio (ms/quadro) | Tempo p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| video1 | 675 | 100,0% | 1 | 0 | 0 | 0 | 22 | 12,7% | 0 | 0 | 1,8 | 2,1 | 0 | 7,3 | 8,8 |
| video2 | 360 | 100,0% | 1 | 0 | 0 | 0 | 12 | 22,1% | 0 | 0 | 1,2 | 0,8 | 0 | 7,2 | 8,8 |
| todos | 1035 | 100,0% | 2 | 0 | 0 | 0 | 34 | 8,4% | 0 | 0 | 1,7 | 1,5 | 0 | 7,3 | 8,8 |

Rodada oficial do relatório, em 10/12/2026, na main `c748eb9`: notebook com Intel Core i7-13650HX e 30 GiB de RAM, Linux, Python 3.14.4. Todos os resultados e tempos do relatório saem desta rodada. Os tempos variam de uma execução para outra em alguns décimos de ms; numa máquina de nuvem (CPU), a mesma medição deu 28,4 e 26,8 ms/quadro, então só faz sentido comparar tempos medidos na mesma máquina.
