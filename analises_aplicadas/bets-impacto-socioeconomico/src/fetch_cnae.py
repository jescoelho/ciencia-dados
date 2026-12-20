"""Pix recebido por seção CNAE do recebedor (BC/Olinda), agregado por mês, setor e natureza (B2B/P2B...).
Uso: python3 -I fetch_cnae.py <pasta_de_dados>"""
import sys, json, csv, urllib.request, urllib.parse, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OUT = Path(sys.argv[1])
B = "https://olinda.bcb.gov.br/olinda/servico/Pix_DadosAbertos/versao/v1/odata/CnaePorteRecebedor(Database=@Database)"
def fetch(ym):
    rows, skip = [], 0
    while True:
        q = f"@Database='{ym}'&$filter=AnoMes eq {ym}&$top=10000&$format=json"
        for i in range(6):
            try:
                v = json.load(urllib.request.urlopen(B + "?" + urllib.parse.quote(q, safe="@='&$"), timeout=120))["value"]
                break
            except Exception:
                if i == 5: raise
                time.sleep(4 * (i + 1))
        rows += v
        break
    agg = defaultdict(lambda: [0, 0.0])
    for r in rows:
        k = (ym, r["cnssecao"], r["naturezarel"], r["finalidade"])
        agg[k][0] += r["qtlanliq"] or 0; agg[k][1] += r["vllanliq"] or 0.0
    print(ym, len(rows), flush=True)
    return agg
months = [f"{y}{m:02d}" for y in range(2023, 2027) for m in range(1, 13) if f"{y}{m:02d}" <= "202611"]
with open(OUT / "pix_cnae.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["AnoMes", "secao", "natureza", "finalidade", "qtd", "valor"])
    with ThreadPoolExecutor(2) as ex:
        for agg in ex.map(fetch, months):
            for (ym, s, n, fi), (q, v) in agg.items(): w.writerow([ym, s, n, fi, q, round(v, 2)])
