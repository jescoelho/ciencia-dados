# Proibição das bets no Brasil: o que os dados públicos mostram

Análise do efeito da **MP 1.394/2026** (25/09/2026), que proibiu a exploração, a oferta e a publicidade de apostas de quota fixa, sobre o ambiente socioeconômico, usando apenas dados abertos do Banco Central e do IBGE. Dados até **novembro de 2026**.

> **Pergunta:** dá para medir o impacto da proibição? Resposta curta: dá para estimar partes dele, não para calcular um número único.

## Resultado em uma frase

O Pix para o setor onde as bets são classificadas caiu cerca de **89%** de setembro para outubro, muito além de qualquer oscilação normal. **Fora desse setor, os dados públicos de outubro e novembro não mostram um salto equivalente** em compras (Pix para outras empresas, Pix das pessoas físicas, varejo do IBGE).

| Indicador | Resultado | Fora do normal? |
|---|---|---|
| Pix de pessoas físicas para o setor "Artes, cultura, esporte e recreação" | R$ 25,1 bi (set) para R$ 2,8 bi (out): **−89%** | Sim (−7,5 vezes a oscilação típica) |
| Pix para o resto das empresas, out. | **+0,6%** além do padrão sazonal (oscilação normal ±4,9%) | Não |
| Pix das pessoas físicas, nº de operações, out. | **−2,6%** além do padrão (±2,4%) | Não |
| Varejo IBGE, volume, out. contra out./2025 | **+1,7%** (igual a set.) | Não |
| Inadimplência de pessoas físicas, out. | 6,13% (4,99% um ano antes) | Dado em grande parte anterior à MP |

As alegações de imprensa e entidades de varejo (queda de ~10% no Pix, alta de ~5,7% nos supermercados) **não aparecem com essa força** nos dados públicos mensais. Podem vir de medidas semanais ou privadas.

## Como foi feito

1. Mede o Pix de pessoas físicas para empresas do setor CNAE seção R.
2. Para cada série, calcula a **surpresa sazonal**: variação do mês menos a variação média do mesmo mês nos anos anteriores (até 3). Isso retira efeitos de 13º salário, Black Friday etc.
3. Compara a surpresa de out/nov-2026 com o tamanho típico das surpresas (desvio padrão, fev/2024 a ago/2026). Passa de 2 vezes: marcado "fora do normal".
4. Aplica o mesmo teste a outros setores do Pix, ao Pix total das pessoas físicas e ao varejo por atividade.

Detalhes e limites em [`docs/metodologia.md`](docs/metodologia.md).

## O que não dá para afirmar

- **Para onde foi o dinheiro.** Poupança, pagamento de dívidas, sites ilegais, dinheiro em espécie, cartão e Pix entre pessoas ficam fora das séries usadas. Além disso, o valor da queda é fluxo bruto (o mesmo dinheiro entra e sai das plataformas várias vezes), então a perda líquida dos apostadores é bem menor.
- **Efeito causal.** Não há grupo de comparação, porque o país todo foi afetado ao mesmo tempo.
- **Efeito sobre dívida e atraso.** Os dados oficiais são poucos depois da MP.
- O setor R inclui também clubes, academias e ingressos: é uma medida aproximada, um limite superior para as apostas.

## Estrutura

```
.
├── README.md
├── Makefile                  # make all: baixa, analisa e prepara tabelas
├── requirements.txt
├── src/
│   ├── fetch.py              # Pix por município, séries SGS (BC) e PMC (IBGE)
│   ├── fetch_cnae.py         # Pix por setor (CNAE) do recebedor
│   ├── analysis.py           # surpresa sazonal e testes
│   └── prep_pub.py           # tabelas finais, já arredondadas
├── data/
│   ├── raw/                  # baixado por make fetch (não versionado, ~16 MB)
│   └── processed/
│       ├── out/              # resultados da análise
│       └── pub/              # tabelas usadas na página-resumo
└── docs/
    ├── metodologia.md
    └── roadmap_v2.md
```

## Como reproduzir

```bash
pip install -r requirements.txt
make all            # ou: make fetch / make analyze / make publish
```

A saída de `make analyze` e `make publish` foi conferida contra os arquivos de `data/processed/` (idêntica na versão publicada).

## Fontes

- Banco Central do Brasil: Pix (dados abertos, por setor do recebedor e por município); séries temporais SGS 29037, 29038, 29034, 21084 e 21112 (endividamento, comprometimento de renda e inadimplência).
- IBGE: Pesquisa Mensal de Comércio, tabelas 8880 e 8882 (SIDRA).
- Contexto legal: [MP 1.394/2026 (Agência Senado)](https://www12.senado.leg.br/noticias/materias/2026/09/28/mp-proibe-bets-e-determina-encerramento-das-operacoes-em-30-dias).

Pix até nov/2026 (dez/2026 está incompleto e foi excluído), varejo e inadimplência até out/2026, endividamento até set/2026.

## Próximos passos

Veja [`docs/roadmap_v2.md`](docs/roadmap_v2.md). Em resumo: atualizar com os dados que faltam, criar um grupo de comparação por município e tentar separar o que são apostas dentro do setor R.
