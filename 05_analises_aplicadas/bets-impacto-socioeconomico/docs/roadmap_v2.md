# Roadmap da v2

Em ordem de retorno sobre esforço.

## 1. Atualizar (baixo esforço)
- [ ] Rodar `make all` quando saírem: varejo de nov/2026 (IBGE), crédito de out/nov (BC) e Pix de dez/2026.
- [ ] Versionar o resultado em `data/processed/` com data de corte no README.

## 2. Contrafactual melhor (médio)
- [ ] Trocar a "surpresa sazonal" por modelo de séries temporais (SARIMA ou controle sintético) com intervalo de confiança.
- [ ] Ajustar para múltiplos testes (por exemplo, Benjamini-Hochberg) nas tabelas por setor.

## 3. Grupo de comparação por município (médio, maior ganho)
- [ ] Medir a intensidade de apostas por município antes da MP (Pix para o setor R por habitante).
- [ ] Diferenças em diferenças: municípios de alta intensidade contra baixa, antes e depois de 25/09/2026.
- [ ] Reportar o efeito estimado com margem de erro, em vez de "dentro/fora do normal".

## 4. Medida mais limpa das bets (médio)
- [ ] Isolar apostas dentro da seção R com CNAE mais detalhado ou a lista de operadoras autorizadas.
- [ ] Separar fluxo bruto de líquido (depósitos contra saques por plataforma, quando houver dado).

## 5. Para onde foi o dinheiro (alto esforço)
- [ ] Pix entre pessoas físicas e cripto (sites ilegais).
- [ ] Depósitos, poupança e amortização de crédito.
- [ ] Consumo por cartão.
- [ ] Pesquisa de Orçamentos Familiares (IBGE) e estudos do BC ou de bancos com dados anonimizados.

## 6. Efeitos de segunda ordem (opcional)
- [ ] Arrecadação, emprego formal em marketing e esporte (Caged) e patrocínios.

## Primeiro passo sugerido
Itens 3 e 1 juntos: o primeiro cria um controle de verdade, o segundo atualiza o resultado com os dados que faltam.
