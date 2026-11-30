# Complemento: ablação com a retirada só do INSE

Repete a ablação de `complemento_ablacao_indices/` e acrescenta:

- a especificação **M4 − INSE**, que retira do conjunto completo só o INSE. A M5 retira o INSE e o percentual de
  docentes com formação adequada ao mesmo tempo, e a Hipótese 3 trata só do INSE. A decisão sobre a H3 passa a
  usar a M4 − INSE;
- a coluna **n preditores no modelo**: na M7, cada tema dos questionários vira um índice, e o modelo recebe 50
  preditores (INSE, formação docente, 4 de geografia, 19 índices do professor e 25 do diretor) no lugar de 363.

| Campo | Valor |
|---|---|
| Modo | completo (citável no texto) |
| Semente | 2110 |
| Commit do código | `0942dab` |
| Data da execução | 01/12/2026 (duração: 9,4 min) |
| Base e partição | idênticas às da execução principal (604 escolas, 363 variáveis) |
| Modelo | o selecionado (linear nas duas trilhas), reproduzido com a mesma semente |

## Resultado da M4 − INSE (contra M4)

| Trilha | Δ MAE | IC95% | Aumento relativo |
|---|---|---|---|
| Proporção | +0,0114 | [0,0076; 0,0152] | 6,9% |
| Proficiência | +0,626 | [0,387; 0,866] | 3,6% |

As demais especificações reproduzem `complemento_ablacao_indices/`: idênticas na proficiência e com diferença
máxima de 0,000009 no MAE da proporção, efeito do otimizador iterativo do *fractional logit*.

Δ MAE é a diferença nas mesmas dobras (5 × 5), com IC95% pelo t corrigido de Nadeau e Bengio (2003).
A validação cruzada usa as 604 escolas, com os hiperparâmetros escolhidos no treino.

## Como reproduzir

```bash
uv sync --frozen
make dados-snapshot
git checkout 0942dab
uv run python -m saeb_alfab.pipeline --modo completo --apenas ablacao
```
