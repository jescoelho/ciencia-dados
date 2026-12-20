"""Prepara os arquivos que a página lê (valores já arredondados como serão exibidos).
Uso: python3 -I prep_pub.py <pasta_out> <pasta_pub> <analysis.py>"""
import sys, json, math
import pandas as pd, numpy as np
from pathlib import Path
OUT, PUB, CODE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); PUB.mkdir(exist_ok=True, parents=True)
res = json.load(open(OUT/"resultados.json"))
iso = lambda s: pd.to_datetime(s).strftime("%Y-%m-%d")

# 1) Pix para o setor R (apostas/recreação), mensal
r = pd.read_csv(OUT/"serie_setor_R.csv"); r.columns = ["mes", "valor", "qtd"]
pd.DataFrame({"mes": r.mes.map(iso), "valor_bi": (r.valor/1e9).round(1), "qtd_mi": (r.qtd/1e6).round(1)}).to_csv(PUB/"pix_recreacao.csv", index=False)

# 2) Setores (variação fora do padrão sazonal em out/2026)
NOMES = {"A":"Agropecuária","C":"Indústria","D":"Eletricidade e gás","E":"Água e esgoto","F":"Construção","G":"Comércio","H":"Transporte e correio",
         "I":"Alojamento e alimentação","J":"Informação e comunicação","K":"Atividades financeiras","L":"Atividades imobiliárias",
         "M":"Serviços profissionais","N":"Serviços administrativos","P":"Educação","Q":"Saúde","R":"Artes, esporte e recreação","S":"Outros serviços"}
s = pd.read_csv(OUT/"surpresa_setores.csv")
s["setor"] = s.cod.map(NOMES)
s["variacao_pct"] = ((np.exp(s.out) - 1) * 100).round(1)
s["ruido_pct"] = ((np.exp(s.ruido) - 1) * 100).round(1)
s["z"] = s.z_out.round(1)
s["fora_do_normal"] = np.where(s.z_out.abs() >= 2, "Sim", "Não")
top = s[s.cod != "R"].sort_values("valor_set_bi", ascending=False).head(8)
flag = s[(s.cod != "R") & (s.z_out.abs() >= 2) & (~s.cod.isin(top.cod))]
sel = pd.concat([s[s.cod == "R"], top, flag])
sel["valor_set_bi"] = sel.valor_set_bi.round(1)
sel[["cod", "setor", "valor_set_bi", "variacao_pct", "ruido_pct", "z", "fora_do_normal"]].to_csv(PUB/"pix_setores.csv", index=False)

# 3) Pix das pessoas físicas, crescimento sobre o mesmo mês do ano anterior
p = pd.read_csv(OUT/"pix_pf.csv"); p.columns = ["mes", "qt", "vl", "yoy_qtd", "yoy_val"]
pd.DataFrame({"mes": p.mes.map(iso), "yoy_qtd": p.yoy_qtd.round(1), "yoy_val": p.yoy_val.round(1)}).to_csv(PUB/"pix_pf.csv", index=False)

# 4) Varejo IBGE por atividade
v = pd.read_csv(OUT/"varejo_atividades.csv")
v["z"] = v.z.round(1); v["fora_do_normal"] = np.where(v.z.abs() >= 2, "Sim", "Não")
v = v.rename(columns={"yoy_set": "set_aa", "yoy_out": "out_aa", "mudanca_pp": "mudanca_pp", "ruido_pp": "ruido_pp"})
for c in ["set_aa", "out_aa", "mudanca_pp", "ruido_pp"]: v[c] = v[c].round(1)
v[["atividade", "set_aa", "out_aa", "mudanca_pp", "ruido_pp", "z", "fora_do_normal"]].to_csv(PUB/"varejo.csv", index=False)

# 5) Crédito das famílias
c = pd.read_csv(OUT/"credito_familias.csv"); c["mes"] = c.iloc[:, 0].map(iso)
c = c.drop(columns=c.columns[0]).round(2); c = c[["mes"] + [k for k in c.columns if k != "mes"]]
c.to_csv(PUB/"credito.csv", index=False)

# 6) Resumo (um linha) + código
b, fr, pf = res["bets_proxy"], res["fora_de_R"], res["pix_pf_total"]["QT_PagadorPF"]
vt = next(x for x in res["varejo"] if x["atividade"] == "Varejo total"); vs = next(x for x in res["varejo"] if x["atividade"] == "Supermercados e alimentos")
cr = res["credito"]
z_rest = math.log(1 + fr["surpresa_out_pct"]/100) / math.log(1 + fr["ruido_pct"]/100)
sx = {x["cod"]: x for x in res["setores"]}
row = dict(
  set_bi=round(b["sep26_bi"],1), out_bi=round(b["oct26_bi"],1), nov_bi=round(b["nov26_bi"],1), base_bi=round(b["base_jan_ago26_bi"],1),
  queda_out_pct=round(b["queda_out_vs_set_pct"],1), queda_outnov_base_pct=round(b["queda_outnov_vs_base_pct"],1), reducao_mensal_bi=round(b["reducao_mensal_bi"],1),
  z_r=round(sx["R"]["z_out"],1),
  resto_surpresa_out_pct=round(fr["surpresa_out_pct"],1), resto_ruido_pct=round(fr["ruido_pct"],1), resto_excedente_out_bi=round(fr["excedente_out_bi"],1), z_resto=round(z_rest,1),
  pf_surpresa_out_pct=round(pf["out_pct"],1), pf_surpresa_nov_pct=round(pf["nov_pct"],1), pf_ruido_pct=round(pf["ruido_pct"],1), z_pf=round(pf["z_out"],1),
  pf_yoy_set=round(pf["yoy_set"],1), pf_yoy_out=round(pf["yoy_out"],1), pf_yoy_nov=round(pf["yoy_nov"],1),
  varejo_set_aa=round(vt["yoy_set"],1), varejo_out_aa=round(vt["yoy_out"],1), varejo_ruido_pp=round(vt["ruido_pp"],1), z_varejo=round(vt["z"],1),
  super_out_aa=round(vs["yoy_out"],1),
  inad_out=cr["inadimplencia_pf_total"]["ultimo"], inad_out_ano_ant=None, endiv_set=cr["endividamento_total"]["ultimo"], endiv_set_ano_ant=cr["endividamento_total"]["set25"])
cc = pd.read_csv(PUB/"credito.csv").set_index("mes")
row["inad_out_ano_ant"] = float(cc.loc["2025-10-01", "inadimplencia_pf_total"])
row["inad_out"] = float(cc.loc["2026-10-01", "inadimplencia_pf_total"])
meta = [dict(label="analysis.py", value=CODE.read_text(), type="code", lang="python"),
        dict(label="Entradas", value="Pix por setor do recebedor, Pix por município e crédito das famílias (Banco Central); varejo (IBGE, tabelas 8880 e 8882)."),
        dict(label="Dados até", value="Pix: nov/2026. Varejo: out/2026. Inadimplência: out/2026. Endividamento: set/2026.")]
json.dump(dict(rows=[row], meta=meta), open(PUB/"resumo.json", "w"), ensure_ascii=False)
print(json.dumps(row, ensure_ascii=False, indent=0)); print(sel[["cod","setor","valor_set_bi","variacao_pct","z","fora_do_normal"]].to_string())
