# Escolha da escala de processamento

Registro da Etapa 1 (leitura e padronização): por que os quadros são processados em `ESCALA = 0,5` (1920 × 1080). Código em `src/segmentacao.py` (`reduzir`) e `src/convencoes.py` (`ESCALA`); medição em `src/escolher_escala.py`; discussão no PR #5.

## Resumo

- A 0,5, a redução não muda a pose: com a `segmentar()` do pipeline, o centroide fica a no máximo 0,07 mm e o θI a 0,03° dos valores na resolução original.
- O custo é de ~4 ms a mais por quadro em relação a 0,25 (reduzir + segmentar: ~10,5 ms contra ~6,5 ms), pouco perto dos 5 a 28 ms para decodificar o quadro 4K.
- O motivo é o formato do vídeo: a cor vem em 1920 × 1080. Isso vale para limiares só de cor (r − max(g, b), matiz H), não para S e V do HSV: com a alternativa em HSV, o marcador se parte, e a pose a 0,5 chega a se afastar 33 mm da pose em 4K.

## Por que 0,5: a cor já vem em 1920 × 1080

Os dois vídeos são HEVC `yuvj420p`: o brilho Y vem em 3840 × 2160, mas a cor (Cb, Cr) só em 1920 × 1080, uma amostra para cada bloco de 2 × 2 pixels.

Na conversão para RGB, o Y entra igual nos três canais (R = Y + a·Cr, G = Y − b·Cb − c·Cr, B = Y + d·Cb, com a, b, c, d da matriz de cor). Ele se cancela nas diferenças:

- R − G e R − B dependem só de Cb e Cr;
- portanto r − max(g, b) = min(R − G, R − B) também;
- o matiz H do HSV depende só das razões entre essas diferenças, então também não depende de Y;
- já S = (max − min) / max e V = max dependem de Y.

Consequência: dentro de cada bloco 2 × 2, r − max(g, b) e H são constantes, e a máscara de vermelho em 3840 × 2160 sai em blocos de 2 × 2. Reduzir pela metade junta exatamente esses blocos e não perde informação de cor. As exceções vêm do arredondamento e da saturação dos canais em 0 e 255.

Medição no video1, quadro k = 337 (a amostra do meio, `results/amostras/video1_k0337.jpg`): em quantos blocos 2 × 2 cada grandeza varia (máximo − mínimo > 0). Blocos do marcador são os blocos 2 × 2 com os 4 pixels na máscara r − max(g, b) > 80 com o maior componente, em 3840 × 2160; neste quadro nenhum bloco é misto (só parte dos pixels na máscara), então são 2391 com qualquer das duas definições.

| Grandeza | Blocos constantes no quadro inteiro | Blocos do marcador (2391) em que varia | Variação no marcador: mediana / p95 |
|---|---|---|---|
| r − max(g, b) | 99,9% | 0,2% (5 blocos, todos com algum canal saturado em 0 ou 255) | 0 / 0 |
| H | 99,9% | 0,2% (os mesmos 5) | 0 / 0 |
| S | 86,9% | 89% | 3 / 17,5 |
| V | 63,8% | 89% | 2 / 14 |

Em todos os quadros, a máscara r − max(g, b) > 80 em 3840 × 2160 quase não tem blocos 2 × 2 mistos: 0,012% dos blocos no video1 (no máximo 9 por quadro, em 675 quadros) e 0,035% no video2 (no máximo 14 por quadro, em 360 quadros).

## Medição por escala com a segmentar() (05/12)

Saída de `python src/escolher_escala.py` (1 quadro a cada 10), com o marcador como maior componente da máscara de `segmentacao.segmentar()`. Só as linhas de 1, 0,5 e 0,25; o CSV completo sai em `results/escolha_escala_<método>.csv`.

Método `diferenca` (r − max(g, b) > 85, o do pipeline):

| Vídeo | Escala | Reduzir (ms) | Segmentar (ms) | Área do marcador (px) | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx |
|---|---|---|---|---|---|---|
| video1 | 1 | 0.0 | 101.8 | 9442 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| video1 | 0.5 | 1.2 | 9.3 | 2361 | 0.00 / 0.02 / 0.07 | 0.00 / 0.01 / 0.03 |
| video1 | 0.25 | 3.8 | 2.8 | 588 | 0.27 / 0.69 / 0.97 | 0.21 / 0.57 / 1.36 |
| video2 | 1 | 0.0 | 93.9 | 9306 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| video2 | 0.5 | 1.2 | 9.6 | 2326 | 0.00 / 0.03 / 0.06 | 0.00 / 0.01 / 0.03 |
| video2 | 0.25 | 3.8 | 2.5 | 579 | 0.22 / 0.54 / 0.75 | 0.28 / 0.66 / 1.24 |

Método `hsv` (alternativa, ver `docs/segmentacao.md`):

| Vídeo | Escala | Segmentar (ms) | Área do marcador (px) | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx |
|---|---|---|---|---|---|
| video1 | 0.5 | 10.8 | 2128 | 0.26 / 0.82 / 18.25 | 0.24 / 0.78 / 14.18 |
| video1 | 0.25 | 3.7 | 546 | 0.54 / 3.15 / 16.56 | 0.56 / 4.67 / 16.14 |
| video2 | 0.5 | 10.6 | 2184 | 0.30 / 1.10 / 33.18 | 0.17 / 0.66 / 43.59 |
| video2 | 0.25 | 3.5 | 567 | 0.73 / 9.70 / 33.26 | 0.48 / 13.19 / 51.27 |

Com HSV, o limiar S ≥ 160 parte o marcador em pedaços, e o maior pedaço muda com a escala: no video2, k = 100, o maior componente tem 4341 px em 3840 × 2160 (o marcador inteiro tem ~9300) e 590 px a 0,5 (~2360 se estivesse inteiro). É o efeito previsto: S depende do brilho, que vem em 3840 × 2160.

## Primeira medição por escala (limiar simples, 04/12)

Medição que fixou a escala, antes de existir a `segmentar()`: limiar r − max(g, b) > 80 e maior componente. Saída de `python src/escolher_escala.py` (1 quadro a cada 10) na época. Para cada quadro, o script calcula centroide e θI com `pose.pose_imagem` (momentos, centroide já em 3840 × 2160), leva o centroide para o mundo com a H_L e compara com o resultado em escala 1.

**video1** (68 quadros)

| Escala | Quadro (px) | Reduzir (ms) | Segmentar (ms) | Área do marcador (px) | Eixo menor (px) | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx |
|---|---|---|---|---|---|---|---|
| 1 | 3840 × 2160 | 0.0 | 192.5 | 9637 | 81.8 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 0.5 | 1920 × 1080 | 1.2 | 12.5 | 2410 | 40.9 | 0.00 / 0.01 / 0.02 | 0.00 / 0.01 / 0.01 |
| 0.25 | 960 × 540 | 4.1 | 3.6 | 602 | 20.4 | 0.25 / 0.52 / 1.01 | 0.21 / 0.74 / 1.32 |
| 0.2 | 768 × 432 | 6.0 | 2.2 | 384 | 16.3 | 0.26 / 0.80 / 1.06 | 0.36 / 0.94 / 1.07 |
| 0.125 | 480 × 270 | 10.1 | 1.0 | 148 | 10.1 | 0.63 / 1.36 / 2.19 | 0.75 / 2.22 / 3.10 |
| 0.1 | 384 × 216 | 10.6 | 0.6 | 94 | 8.0 | 0.89 / 2.11 / 2.50 | 0.94 / 3.06 / 6.01 |

**video2** (36 quadros)

| Escala | Quadro (px) | Reduzir (ms) | Segmentar (ms) | Área do marcador (px) | Eixo menor (px) | Desvio do centroide (mm): mediana / p95 / máx | Desvio de θI (°): mediana / p95 / máx |
|---|---|---|---|---|---|---|---|
| 1 | 3840 × 2160 | 0.0 | 185.1 | 9502 | 80.4 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| 0.5 | 1920 × 1080 | 1.2 | 12.2 | 2376 | 40.2 | 0.00 / 0.01 / 0.03 | 0.00 / 0.00 / 0.01 |
| 0.25 | 960 × 540 | 4.1 | 3.0 | 592 | 20.1 | 0.23 / 0.57 / 0.90 | 0.15 / 0.58 / 0.68 |
| 0.2 | 768 × 432 | 5.5 | 2.0 | 376 | 16.0 | 0.32 / 0.79 / 0.91 | 0.27 / 0.87 / 2.48 |
| 0.125 | 480 × 270 | 10.0 | 1.0 | 146 | 10.0 | 0.58 / 1.52 / 2.09 | 0.37 / 1.36 / 2.12 |
| 0.1 | 384 × 216 | 10.3 | 0.6 | 93 | 7.9 | 0.82 / 1.87 / 2.40 | 0.97 / 2.37 / 5.05 |

- Os desvios medem só o efeito da redução, não o erro absoluto da pose. Com a `segmentar()` (limiar 85), o desvio máximo a 0,5 subiu de 0,03 para 0,07 mm, ainda desprezível.
- Os tempos dependem da máquina (a segmentação em escala 1 levou ~190 ms aqui e ~50 ms em outra máquina do grupo); a comparação entre escalas é o que importa.
- A redução usa `INTER_AREA`. A 0,25, `INTER_NEAREST` desloca o centroide em ~1,5 mm; a 0,5, `INTER_AREA` e `INTER_LINEAR` dão o mesmo resultado.

## Como apresentar no relatório

- O argumento é "erro zero por ~4 ms a mais por quadro", não "0,25 perde precisão": a 0,25 o desvio máximo (1 mm e 1,4°) é pequeno e provavelmente fica abaixo do erro do ground truth manual.
- Explicar por que a máscara sai em blocos 2 × 2 (R − G e R − B não dependem de Y). Isso sustenta a escolha melhor do que só "a cor vem em 1920 × 1080".

## Limites e pendências

- O argumento vale para limiares só de cor. Com S ou V do HSV, a pose a 0,5 chega a se afastar 33 mm da pose em 4K (medido em 05/12, acima); por isso o pipeline usa r − max(g, b).
- Se o limiar ou o método da `segmentar()` mudar, rodar o `escolher_escala.py` de novo.
- `reduzir(q, 1)` devolve o próprio quadro, não uma cópia: não desenhar sobre ele.

## Como reproduzir

```bash
python src/escolher_escala.py                 # todos os vídeos de data/, 1 quadro a cada 10
python src/escolher_escala.py data/video1.MP4 --passo 5
python src/escolher_escala.py --metodo hsv     # com a alternativa em HSV
```

A tabela dos blocos 2 × 2 foi uma medição à parte: ler o quadro k = 337 do video1 com o OpenCV, calcular r − max(g, b) e o HSV (`cv2.cvtColor`) em 3840 × 2160 e, para cada bloco 2 × 2, o máximo menos o mínimo de cada grandeza; o marcador é o maior componente de r − max(g, b) > 80. A contagem de blocos mistos usa a mesma máscara em todos os quadros.
