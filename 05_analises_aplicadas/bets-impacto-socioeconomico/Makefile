PY = python3 -I
RAW = data/raw
OUT = data/processed/out
PUB = data/processed/pub

.PHONY: all fetch analyze publish clean
all: fetch analyze publish

fetch:      ## baixa as séries públicas (BC e IBGE)
	$(PY) src/fetch.py $(RAW)
	$(PY) src/fetch_cnae.py $(RAW)

analyze:    ## roda a análise e grava resultados em data/processed/out
	$(PY) src/analysis.py $(RAW) $(OUT)

publish:    ## gera as tabelas finais usadas na página-resumo
	$(PY) src/prep_pub.py $(OUT) $(PUB) src/analysis.py

clean:
	rm -rf $(OUT)/* $(PUB)/*
