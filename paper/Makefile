# make        -> regenerate numbers from results, build main.pdf
# make clean  -> remove LaTeX by-products
main.pdf: main.tex macros.tex refs.bib sections/*.tex generated/numbers.tex
	pdflatex -interaction=nonstopmode main >/dev/null; bibtex main >/dev/null; \
	pdflatex -interaction=nonstopmode main >/dev/null; pdflatex -interaction=nonstopmode main | grep -E "Warning: (Citation|Reference)|Error" || true
generated/numbers.tex: scripts/make_numbers.py scripts/lm_numbers.py $(wildcard ../results/*.json) \
		$(wildcard ../code/hackonset/toy/results/*.json) $(wildcard ../code/hackonset/results/course/evals/*.jsonl) \
		$(wildcard ../results/course/evals/*.jsonl) $(wildcard ../code/hackonset/results/diag/*.csv) \
		$(wildcard ../code/hackonset/results/diag/*/*.json) $(wildcard ../code/hackonset/results/diag/*/*.csv) \
		$(wildcard ../code/hackonset/results/paper_extra/*)
	cd .. && python3 paper/scripts/make_numbers.py
clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.fls main.fdb_latexmk
.PHONY: clean
