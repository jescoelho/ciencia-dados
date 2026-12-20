"""Análise do efeito da proibição das bets (MP 1.394, 25/set/2026) em séries públicas.
Uso: python3 -I analysis.py <pasta_de_dados> <pasta_de_saida>

Método (simples e auditável):
  1) Mede o tamanho da queda no Pix recebido pelo setor onde as bets são classificadas (CNAE seção R).
  2) "Surpresa sazonal": variação do mês menos a variação média do mesmo mês nos anos anteriores.
     Compara a surpresa de out/nov-2026 com o tamanho normal das surpresas (desvio padrão, 2024-2026/ago).
  3) Aplica o mesmo teste a outros setores do Pix, ao Pix total das pessoas físicas e ao varejo (IBGE).
"""
import sys, json
import numpy as np, pandas as pd
from pathlib import Path
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
R = "R - Artes, cultura, esporte e recreacao"
res = {}

def seasonal_surprise(s, first="2024-02"):
    """s: série mensal (índice datetime). Retorna e_t = dln_t - média(dln do mesmo mês em anos anteriores)."""
    ls = np.log(s); dl = ls.diff()
    e = pd.Series(index=s.index, dtype=float)
    for t in s.index:
        prev = [dl.get(t - pd.DateOffset(years=k)) for k in range(1, 4)]
        prev = [v for v in prev if v is not None and not np.isnan(v)]
        e[t] = dl[t] - np.mean(prev) if prev and not np.isnan(dl[t]) else np.nan
    return e

# ---------- 1) Pix recebido por setor (somente P2B: pessoa física pagando empresa) ----------
c = pd.read_csv(DATA/"pix_cnae.csv"); c["d"] = pd.to_datetime(c.AnoMes.astype(str), format="%Y%m")
p2b = c[(c.natureza == "P2B") & (c.finalidade == "Pix")]
sec = p2b.groupby(["d", "secao"])[["qtd", "valor"]].sum().reset_index()
val = sec.pivot(index="d", columns="secao", values="valor").sort_index()
qtd = sec.pivot(index="d", columns="secao", values="qtd").sort_index()
sep, octo, nov = pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-01")

r = val[R]
base = r.loc["2026-01":"2026-08"].mean()
res["bets_proxy"] = dict(
    sep26_bi=r[sep]/1e9, oct26_bi=r[octo]/1e9, nov26_bi=r[nov]/1e9,
    base_jan_ago26_bi=base/1e9, queda_out_vs_set_pct=(r[octo]/r[sep]-1)*100,
    queda_outnov_vs_base_pct=(r[[octo, nov]].mean()/base-1)*100,
    reducao_mensal_bi=(base - r[[octo, nov]].mean())/1e9,
    total_2025_bi=r.loc["2025"].sum()/1e9,
    qtd_oct_vs_sep_pct=(qtd[R][octo]/qtd[R][sep]-1)*100)
r.to_frame("valor").join(qtd[R].rename("qtd")).loc["2025-01":].to_csv(OUT/"serie_setor_R.csv")

# ---------- 2) Surpresa sazonal por setor (valor P2B) ----------
rows = []
for s in val.columns:
    y = val[s].dropna()
    if len(y) < 40 or y.loc["2025"].sum() < 5e9 or s in ("Pessoa fisica", "Outros"): continue
    e = seasonal_surprise(y)
    noise = e.loc["2024-02":"2026-08"].std()
    rows.append(dict(secao=s.split(" - ")[0] + " - " + s.split(" - ")[1][:38] if " - " in s else s,
                     cod=s.split(" - ")[0] if " - " in s else s,
                     out=e[octo], nov=e[nov], ruido=noise, z_out=e[octo]/noise, z_nov=e[nov]/noise,
                     valor_set_bi=y[sep]/1e9))
sx = pd.DataFrame(rows).sort_values("z_out"); sx.to_csv(OUT/"surpresa_setores.csv", index=False)
res["setores"] = sx.round(3).to_dict("records")

# excedente do P2B fora do setor R (R$) vs queda do R
ex = val.drop(columns=[R, "Pessoa fisica", "Outros"], errors="ignore").sum(axis=1)
e_ex = seasonal_surprise(ex)
exp_oct = ex[sep] * np.exp(np.log(ex[octo]/ex[sep]) - e_ex[octo])   # valor esperado sem a surpresa
exp_nov = ex[octo] * np.exp(np.log(ex[nov]/ex[octo]) - e_ex[nov])
res["fora_de_R"] = dict(surpresa_out_pct=(np.exp(e_ex[octo])-1)*100, surpresa_nov_pct=(np.exp(e_ex[nov])-1)*100,
    ruido_pct=(np.exp(e_ex.loc["2024-02":"2026-08"].std())-1)*100,
    excedente_out_bi=(ex[octo]-exp_oct)/1e9, excedente_nov_bi=(ex[nov]-exp_nov)/1e9)

# ---------- 3) Pix total das pessoas físicas (município) ----------
n = pd.read_csv(DATA/"pix_nacional.csv"); n["d"] = pd.to_datetime(n.AnoMes.astype(str), format="%Y%m"); n = n.set_index("d")
pf = {}
for col in ["QT_PagadorPF", "VL_PagadorPF"]:
    e = seasonal_surprise(n[col]); noise = e.loc["2024-02":"2026-08"].std()
    pf[col] = dict(out_pct=(np.exp(e[octo])-1)*100, nov_pct=(np.exp(e[nov])-1)*100, ruido_pct=(np.exp(noise)-1)*100,
                   z_out=e[octo]/noise, z_nov=e[nov]/noise,
                   yoy_set=(n[col][sep]/n[col][sep - pd.DateOffset(years=1)]-1)*100,
                   yoy_out=(n[col][octo]/n[col][octo - pd.DateOffset(years=1)]-1)*100,
                   yoy_nov=(n[col][nov]/n[col][nov - pd.DateOffset(years=1)]-1)*100)
res["pix_pf_total"] = pf
(n[["QT_PagadorPF", "VL_PagadorPF"]].assign(yoy_qtd=n.QT_PagadorPF.pct_change(12)*100, yoy_val=n.VL_PagadorPF.pct_change(12)*100)
  .loc["2025-01":].to_csv(OUT/"pix_pf.csv"))

# ---------- 4) Varejo (IBGE): variação 12m de cada atividade, set -> out ----------
m = pd.read_csv(DATA/"pmc.csv", dtype={"mes": str}); m["d"] = pd.to_datetime(m.mes, format="%Y%m")
keep = {"Varejo restrito (total)": "Varejo total", "Hipermercados, supermercados, produtos alimentícios, bebidas e fumo": "Supermercados e alimentos",
        "Tecidos, vestuário e calçados": "Vestuário e calçados", "Móveis e eletrodomésticos": "Móveis e eletrodomésticos",
        "Artigos farmacêuticos, médicos, ortopédicos, de perfumaria e cosméticos": "Farmácia e perfumaria",
        "Combustíveis e lubrificantes": "Combustíveis", "Outros artigos de uso pessoal e doméstico": "Outros artigos pessoais"}
vr = []
for k, lab in keep.items():
    g = m[m.atividade == k].set_index("d").sort_index()
    idx = g.indice_volume_2022_100.astype(float)
    yoy = (idx / idx.shift(12) - 1) * 100
    d_yoy = yoy.diff()
    noise = d_yoy.loc["2024-01":"2026-09"].std()
    vr.append(dict(atividade=lab, yoy_set=yoy[sep], yoy_out=yoy[octo], mudanca_pp=d_yoy[octo], ruido_pp=noise, z=d_yoy[octo]/noise))
vr = pd.DataFrame(vr); vr.to_csv(OUT/"varejo_atividades.csv", index=False); res["varejo"] = vr.round(2).to_dict("records")
tot = m[m.atividade == "Varejo restrito (total)"].set_index("d").sort_index()
tot["yoy"] = (tot.indice_volume_2022_100 / tot.indice_volume_2022_100.shift(12) - 1) * 100
tot[["indice_volume_2022_100", "yoy"]].loc["2025-01":].to_csv(OUT/"varejo_total.csv")

# ---------- 5) Crédito das famílias (BC) ----------
s = pd.read_csv(DATA/"sgs.csv"); s["d"] = pd.to_datetime(s.data, format="%d/%m/%Y")
sp = s.pivot(index="d", columns="serie", values="valor").sort_index()
sp.loc["2025-01":].to_csv(OUT/"credito_familias.csv")
res["credito"] = {k: dict(ultimo=float(sp[k].dropna().iloc[-1]), mes=str(sp[k].dropna().index[-1].date()),
                          set26=float(sp[k].get(sep, np.nan)), set25=float(sp[k].get(sep - pd.DateOffset(years=1), np.nan)))
                  for k in sp.columns}
json.dump(res, open(OUT/"resultados.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(res, ensure_ascii=False, indent=1, default=float)[:6500])
