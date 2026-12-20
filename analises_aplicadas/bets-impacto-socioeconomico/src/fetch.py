"""Baixa as séries públicas usadas na análise (BC e IBGE) e grava CSVs.
Uso: python3 -I fetch.py <pasta_de_dados>
"""
import sys, json, csv, urllib.request, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

def get_json(url, tries=4, timeout=120):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            if i == tries - 1: raise
            time.sleep(2 * (i + 1))

# ---------- 1) Pix por município (BC / Olinda) ----------
BASE = ("https://olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/"
        "TransacoesPixPorMunicipio(DataBase=@DataBase)")
def pix_month(ym):
    q = f"@DataBase='{ym}'&$filter=AnoMes eq {ym}&$top=10000&$format=json"
    rows = get_json(BASE + "?" + urllib.parse.quote(q, safe="@='&$"))["value"]
    return ym, rows

months = [f"{y}{m:02d}" for y in range(2023, 2027) for m in range(1, 13)]
months = [m for m in months if m <= "202611"]          # dez/2026 ainda incompleto
nat, mun = [], []
with ThreadPoolExecutor(4) as ex:
    for ym, rows in ex.map(pix_month, months):
        s = lambda k: sum(r[k] for r in rows)
        nat.append(dict(AnoMes=ym, municipios=len(rows),
            QT_PagadorPF=s("QT_PagadorPF"), VL_PagadorPF=s("VL_PagadorPF"),
            QT_PagadorPJ=s("QT_PagadorPJ"), VL_PagadorPJ=s("VL_PagadorPJ"),
            QT_RecebedorPF=s("QT_RecebedorPF"), QT_RecebedorPJ=s("QT_RecebedorPJ"),
            VL_RecebedorPJ=s("VL_RecebedorPJ")))
        for r in rows:
            mun.append([ym, r["Municipio_Ibge"], r["Estado"], r["Regiao"],
                        r["QT_PagadorPF"], r["VL_PagadorPF"], r["QT_PES_PagadorPF"]])
        print("pix", ym, len(rows), flush=True)
with open(OUT/"pix_nacional.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(nat[0])); w.writeheader(); w.writerows(nat)
with open(OUT/"pix_municipio.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["AnoMes","Municipio_Ibge","Estado","Regiao","QT_PagadorPF","VL_PagadorPF","QT_PES_PagadorPF"]); w.writerows(mun)

# ---------- 2) Séries do BC (SGS) ----------
SGS = {29037: "endividamento_total", 29038: "endividamento_ex_habitacional",
       29034: "comprometimento_renda", 21112: "inadimplencia_pf_livres", 21084: "inadimplencia_pf_total"}
with open(OUT/"sgs.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["serie","codigo","data","valor"])
    for code, name in SGS.items():
        d = get_json(f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados?formato=json&dataInicial=01/01/2022")
        for r in d: w.writerow([name, code, r["data"], r["valor"]])
        print("sgs", code, len(d), flush=True)

# ---------- 3) Varejo (IBGE / PMC) ----------
def sidra(path): return get_json("https://apisidra.ibge.gov.br/values" + path)
with open(OUT/"pmc.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["atividade_cod","atividade","mes","indice_volume_2022_100","var_12m_pct"])
    tot = {}
    for v in (7169, 11709):
        for r in sidra(f"/t/8880/n1/all/v/{v}/p/202201-202610/c11046/56734")[1:]:
            tot.setdefault(r["D3C"], {})[v] = r["V"]
    for mes, d in sorted(tot.items()): w.writerow(["0","Varejo restrito (total)",mes,d.get(7169),d.get(11709)])
    acts = {}
    for v in (7169, 11709):
        for r in sidra(f"/t/8882/n1/all/v/{v}/p/202201-202610/c11046/56734/c85/all")[1:]:
            acts.setdefault((r["D5C"], r["D5N"], r["D3C"]), {})[v] = r["V"]
    for (c, n, mes), d in sorted(acts.items(), key=lambda x: (x[0][0], x[0][2])):
        w.writerow([c, n, mes, d.get(7169), d.get(11709)])
print("ok")
