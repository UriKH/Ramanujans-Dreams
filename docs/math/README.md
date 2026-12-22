# Mathematical documentation

LaTeX sources of the mathematical documentation of RD: the definitions, algorithms and the reasons behind each
mathematical choice. `rd-math.pdf` is the compiled version.

- `main.tex` — the document; `preamble.tex` — packages and shared notation; `chapters/` — one file per topic;
  `references.bib` — bibliography.
- Build: `./build.sh` (needs [tectonic](https://tectonic-typesetting.github.io): `brew install tectonic`).
  Any LaTeX distribution works too: `latexmk -pdf main.tex`.
- Every algorithm names its implementation (`\impl{...}`), so the text and the code can be checked against each other.
