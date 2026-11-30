# Complemento: coeficientes do modelo linear selecionado

O modelo selecionado é o linear (Elastic Net) nas duas trilhas. Estas tabelas trazem seus coeficientes, ajustados
no treino (483 escolas), uma linha por coluna de entrada (429 colunas: as 363 variáveis com as categorias em
one-hot), em ordem de módulo.

As colunas não nominais, inclusive as binárias, entram padronizadas: o coeficiente é a variação prevista por um
desvio-padrão. As categorias one-hot não são padronizadas. Na proporção de alfabetizados o modelo é um
*fractional logit*, e os coeficientes estão na escala logit. Na proficiência, estão em pontos da escala Saeb.

| Campo | Valor |
|---|---|
| Modo | completo (citável no texto) |
| Semente | 2110 |
| Commit do código | `0942dab` |
| Data da execução | 01/12/2026 (duração: 7,3 min) |
| Base e partição | idênticas às da execução principal |

| Arquivo | Conteúdo |
|---|---|
| `03_coeficientes_{prop,prof}` | coluna, variável de origem, tema e coeficiente |
| `03_coeficientes_resumo_{prop,prof}` | colunas e coeficientes diferentes de zero por bloco |

Coeficientes diferentes de zero: 79 de 429 na proporção e 160 de 429 na proficiência.

## Como reproduzir

```bash
uv sync --frozen
make dados-snapshot
git checkout 0942dab
uv run python -m saeb_alfab.pipeline --modo completo --apenas coeficientes
```
