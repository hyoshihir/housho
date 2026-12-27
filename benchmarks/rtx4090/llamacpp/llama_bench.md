| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| muse-glimmer 30B IQ4_XS - 4.25 bpw |  14.59 GiB |    27.85 B | CUDA       |  99 |   1 |           pp512 |     3695.01 ± 381.25 |
| muse-glimmer 30B IQ4_XS - 4.25 bpw |  14.59 GiB |    27.85 B | CUDA       |  99 |   1 |          pp2048 |      3940.10 ± 79.55 |
| muse-glimmer 30B IQ4_XS - 4.25 bpw |  14.59 GiB |    27.85 B | CUDA       |  99 |   1 |           tg128 |         56.90 ± 0.08 |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | CUDA       |  99 |   1 |           pp512 |     3890.78 ± 465.34 |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | CUDA       |  99 |   1 |          pp2048 |      4046.31 ± 41.52 |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | CUDA       |  99 |   1 |           tg128 |         57.75 ± 0.29 |
