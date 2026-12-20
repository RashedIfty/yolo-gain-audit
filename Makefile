# Reproduce every number, table and figure from the released run outputs (results/a*_s*/runs/*/done.json + preds).
PY ?= .venv/bin/python
.PHONY: test check tables analysis figures numbers paper all release
test:      ; $(PY) -m pytest -q tests/test_modules.py tests/test_prep.py && $(PY) analysis/sim_check.py
check:     ; $(PY) analysis/check_complete.py
tables:    ; $(PY) analysis/image_level.py build
analysis:  ; $(PY) analysis/final.py --B 2000 && $(PY) analysis/post_reset.py
figures:   ; $(PY) analysis/figures.py && $(PY) analysis/graphical_abstract.py
numbers:   ; $(PY) analysis/make_numbers.py
paper: figures numbers ; cd paper && latexmk -pdf -interaction=nonstopmode manuscript.tex
all: test check tables analysis paper
release:   ; $(PY) tools/make_release.py
