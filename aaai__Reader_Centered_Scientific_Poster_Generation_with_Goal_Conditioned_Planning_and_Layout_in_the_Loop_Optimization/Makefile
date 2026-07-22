all: main.pdf

main.pdf: main.tex paper_content.tex preamble.tex references.bib aaai2027.sty aaai2027.bst
	pdflatex -interaction=nonstopmode main.tex
	bibtex8 main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

camera_ready.pdf: camera_ready.tex paper_content.tex preamble.tex references.bib aaai2027.sty aaai2027.bst
	pdflatex -interaction=nonstopmode camera_ready.tex
	bibtex8 camera_ready
	pdflatex -interaction=nonstopmode camera_ready.tex
	pdflatex -interaction=nonstopmode camera_ready.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fdb_latexmk *.fls
