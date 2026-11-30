# Complemento: análises descritivas

Análises descritivas da base por escola para o capítulo de Resultados, portadas do notebook do TCC 1 para o
pacote (`saeb_alfab/descritivas.py`). Toda média que descreve a rede sai sem peso e com o peso amostral da
escola (decisão D2, Seção 3.3).

| Campo | Valor |
|---|---|
| Modo | completo (citável no texto) |
| Semente | 2110 |
| Commit do código | `0e37689` |
| Data da execução | 24/11/2026 |
| Base | idêntica à da execução principal (604 escolas, 363 variáveis) |

## Tabelas

| Arquivo | Conteúdo |
|---|---|
| `01_unidade_analise` | alunos, turmas, escolas, ICC da proficiência (escola e turma) e da alfabetização, % de escolas com mais de uma turma: coorte interna e população principal |
| `01_desfechos` | estatísticas dos desfechos, do nº de alunos e de turmas, com a média com peso |
| `01_desfechos_por_geografia` | por região, localização e área: escolas, alunos, INSE médio e desfechos sem e com peso |
| `01_desfechos_por_inse` | desfechos por nível de INSE, sem e com peso (os níveis I e VII têm uma escola cada) |
| `01_inse_sozinho` | Spearman entre INSE e desfecho e R² da média por nível de INSE |
| `01_funil_binomial` | % de escolas fora da banda de 95% do acaso binomial |
| `01_cobertura_por_variavel` | por item: não resposta, ausência na base por escola (regra dos 30%) e ausência ponderada |
| `01_cobertura_por_tema` | o mesmo, agregado por tema |
| `01_ausencia_informativa` | desfechos das escolas com e sem questionário de professor e de diretor (SMD e Mann-Whitney) |
| `01_vies_selecao_inse` | rede pública com n ≥ 10: escolas com e sem INSE (SMD e Mann-Whitney) |
| `01_cor_composicao` | % de professores e diretores pretos ou pardos por região, faixa de INSE e localização |
| `01_cor_associacao_bruta` | desfechos por cor do diretor e por composição racial dos professores |
| `01_cor_por_faixa_de_inse` | a mesma associação dentro de cada faixa de INSE |

## Figuras

| Arquivo | Conteúdo |
|---|---|
| `01_desfechos_distribuicao.png` | distribuição dos dois desfechos, com as médias sem e com peso e o corte de 743 |
| `01_desfechos_por_inse.png` | desfechos por faixa de INSE, sem e com peso, com IC 95% (escolas efetivas de Kish no ponderado) |
| `01_funil_binomial.png` | proporção de alfabetizados × alunos avaliados, com a banda de 95% do acaso binomial |

## Como reproduzir

```bash
uv sync --frozen
make dados-snapshot
git checkout 0e37689
uv run python -m saeb_alfab.pipeline --modo completo --apenas descritivas
```

## Acréscimo: unicidade dos questionários (commit `ef2b140`)

`01_unicidade_questionarios` foi gerada depois, pela mesma etapa (`--apenas descritivas`, modo completo, semente
2110, código `ef2b140`, proveniência em `run_info_unicidade.json`). Todas as demais tabelas dessa nova execução
saíram idênticas, byte a byte, às congeladas aqui. Depois dos filtros, há 1.045 questionários de professor para
1.045 turmas e 904 de diretor para 904 escolas, sem chave repetida.

## Acréscimo: ruído de amostragem dos desfechos (commit `0942dab`)

`01_ruido_desfechos` foi gerada depois, pela mesma etapa (`--apenas descritivas`, modo completo, semente 2110,
código `0942dab`, proveniência em `run_info_ruido.json`). Todas as demais tabelas dessa nova execução saíram
idênticas, byte a byte, às congeladas aqui. Para cada escola, a variância de amostragem da média é s²/n (na
proporção, p(1−p)/(n−1)). A parcela de ruído é a média dessa variância sobre a variância do desfecho entre
escolas, e a confiabilidade é 1 − parcela. Na proporção de alfabetizados, a parcela é de 16,1% (18,5% nas escolas
com 10 a 14 alunos). Na proficiência média, é de 12,4%. Sem peso amostral.
