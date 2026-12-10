PYTHON ?= python3

.PHONY: all test tables figures clean

all: test tables figures

test:
	$(PYTHON) -m pytest

tables:
	$(PYTHON) scripts/reproduce_tables.py --out-dir out/tables

figures:
	$(PYTHON) scripts/reproduce_figures.py --out-dir out/figures

clean:
	rm -rf out/
