# Metodologia e limites

## Séries

| Série | Fonte | Uso |
|---|---|---|
| Pix de pessoa física para empresa (P2B), por seção CNAE do recebedor | BC, Olinda `CnaePorteRecebedor` | Seção R como proxy de apostas; demais seções como teste de desvio de gasto |
| Pix por município | BC, Olinda `TransacoesPixPorMunicipio` | Agregado nacional do Pix das pessoas físicas (nº e valor) |
| Volume do varejo, total e por atividade | IBGE SIDRA 8880 e 8882 (classificação c11046=56734) | Consumo |
| Endividamento, comprometimento de renda, inadimplência | BC SGS 29037, 29038, 29034, 21084, 21112 | Contexto de crédito |

## Cálculo

1. `dln_t = ln(x_t) − ln(x_{t−1})`.
2. **Surpresa sazonal** `e_t = dln_t − média(dln do mesmo mês nos até 3 anos anteriores)`.
3. **Oscilação normal** = desvio padrão de `e_t` de fev/2024 a ago/2026.
4. **z = e_t / oscilação normal**. Marcado "fora do normal" quando |z| ≥ 2.

Para a queda do setor R, também se compara a média de out–nov/2026 com a média de jan–ago/2026.

## Limites

- **Sem grupo de comparação.** O padrão dos anos anteriores é o contrafactual. A v2 propõe um controle por município.
- **Histórico curto.** A oscilação normal é uma estimativa.
- **Muitos testes.** Ao testar vários setores, algum passa de |z| ≥ 2 por acaso (Educação: z = −2,6, provável alarme falso). Nenhum ajuste para múltiplos testes foi aplicado.
- **Proxy imperfeita.** A seção R mistura apostas, clubes, academias e ingressos.
- **Fluxo bruto.** O Pix para o setor inclui depósitos que voltam como saques; não é perda líquida.
- **Canais fora do escopo.** Poupança, amortização de dívida, sites ilegais, dinheiro, cartão e Pix entre pessoas não são medidos.
- **Peculiaridades da API do BC (Olinda).** `$skip` retorna erro 500; usar `$top=10000` sem paginação. Para o serviço por município, `DataBase` devolve vários meses, então é preciso filtrar `AnoMes`.
