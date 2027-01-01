# Tensors, Fields, and Algorithms

*An Introduction to Arithmetic Tensor Geometry for Undergraduates*

**Work in progress, version 0.9.1 (January 2027).** Content and numbering may still change.

A matrix has one rank, whatever field you compute it over. A tensor does
not. The $2\times2\times2$ array with slices
$\begin{pmatrix}1&0\\0&1\end{pmatrix}$ and $\begin{pmatrix}0&-1\\1&0\end{pmatrix}$
has rank 2 over $\mathbb C$ and rank 3 over $\mathbb R$. Over $\mathbb F_p$
its rank is 2 exactly when $p\equiv1\pmod4$. This book is about that
phenomenon. It studies tensors through the polynomial equations they
satisfy, and it keeps track of the field of definition throughout. It
ends with Strassen's asymptotic spectrum of tensors and the 2026
planar/arithmetic framework (Chapter 8).

The built PDF is committed as
[`Arithmetic-Tensor-Geometry.pdf`](Arithmetic-Tensor-Geometry.pdf).
It changes with the book. Numbered versions stay available on the
[releases page](https://github.com/tapir442/arithmetic-tensor-geometry/releases).
A plus sign after the number, as in 0.9.1+, marks a PDF that has changed
since that version.

## Contents

| Chapter | Topics |
|---|---|
| 1. Tensors as Arrays and as Multilinear Maps | arrays, tensor products, flattenings, rank one tensors and $2\times2$ minors |
| 2. Rank and the Field of Definition | tensor rank, the $2\times2\times2$ case, Strassen's algorithm, changing the field |
| 3. The Segre Variety | affine varieties and ideals, implicitization, the Segre map, points over finite fields |
| 4. Border Rank and Secant Varieties | the W tensor, secant varieties, Cayley's hyperdeterminant |
| 5. Counting Tensors over Finite Fields | rank distribution of $2\times2\times2$ tensors over $\mathbb F_q$, zeta functions |
| 6. Symmetric Tensors and Waring Rank | binary forms, apolarity, Sylvester's algorithm, rank over $\mathbb Q,\mathbb R,\mathbb C,\mathbb F_p$ |
| 7. Algorithms | rank of $2\times2\times2$ tensors over any field, exhaustive search, NP-hardness of rank, elimination, Kruskal's uniqueness theorem, decompositions |
| 8. The Asymptotic Spectrum and Arithmetic Tensor Geometry | asymptotic rank and subrank, Strassen's spectrum and duality, quantum functionals and moment polytopes, the tau theorem, the laser method and barriers, Shannon capacity, cap sets, tensors in the plane, the two-error bound, field traces, adelic comparison |
| 9. Looking Back and Looking Ahead | summary of the book, applications outside mathematics, open problems, projects |
| Appendix A | software and notation |
| Appendix B | a map of the literature, by date and thread |
| Appendix C | glossary |
| Appendix D | solutions to selected exercises (followed by the Further Reading and an index) |

Chapters 1–3 are the core. Chapters 4, 5 and 6 depend on them but only
lightly on each other. Chapter 8 uses Chapters 1, 2 and 4. Every section
ends with exercises; those marked **(C)** need a computer.

## Prerequisites

Linear algebra and a first course in abstract algebra: groups, rings,
fields, ideals, and the basic theory of field extensions. No algebraic
geometry is assumed. Chapter 8 also uses a little probability (Gaussian
vectors, Shannon entropy).

## A few results from the book

- The rotation tensor above has rank 2 over $\mathbb F_p$ exactly when $p\equiv1\pmod4$, and the hyperdeterminant explains why (Chapters 2, 4, 5).
- Real binary cubics have two typical ranks, 2 and 3, according to the number of real roots (Chapter 6).
- Computing tensor rank over a field is as hard as solving polynomial equations over it, and so NP-hard over every field; proved in full (Chapter 7).
- A tensor decomposition that satisfies Kruskal's condition is the only one of its length, over every extension field; proved in full (Chapter 7).
- The W tensor has rank 3, border rank 2, asymptotic rank 2, and asymptotic subrank $2^{h(1/3)}\approx1.89$ (Chapters 4, 8).
- Over $\mathbb R$ the rotation tensor satisfies $T\otimes T\cong T\oplus T$, because $\mathbb C\otimes_{\mathbb R}\mathbb C\cong\mathbb C\times\mathbb C$. So its asymptotic rank is 2 although its border rank is 3 (Chapter 8).
- The exponent of matrix multiplication satisfies $\omega<2.404$, proved by the laser method (Chapter 8).
- A cap set in $\mathbb F_3^n$ has at most $2.756^n$ elements, proved in full by slice rank (Chapter 8).
- The geometric cost of a network of wires in the plane is an average of its cut ranks over random lines, and a regular pentagram has cost exponent $1+\sqrt5$ (Chapter 8, §5).

## Research status

Chapters 1–7 and §§1–4 of Chapter 8 present established mathematics.
§§5–7 of Chapter 8 are based on 2026 preprints that have **not been
refereed**. Chapter 8 labels every cited result as *classical theorem*,
*recent theorem*, *research claim* or *proved here*. Its §8 lists the
sources of the research claims, with versions and theorem numbers.

The book itself has not been peer reviewed either (see below), so read
it critically.

## Building the book

```sh
latexmk -pdf main.tex
```

This needs a standard TeX Live installation (`amsmath`, `tikz`,
`booktabs`, `mathpazo`, `hyperref`, ...). `main.tex` includes, in
this order, `cover.tex`, `preface.tex`, `ch1.tex` to `ch9.tex`, the
appendices `appendix.tex`, `litmap.tex`, `glossary.tex` and
`solutions.tex`, and the bibliography `biblio.tex`.

## Running the computations

The scripts in `code/` check the computations in the book. They use
Python 3.12 or later with NumPy, SymPy and more-itertools. The
repository is a
[uv](https://docs.astral.sh/uv/) project: `uv run` creates the
environment on first use, with the versions fixed in `uv.lock`.

```sh
uv run pytest                    # runs every script and checks its output
uv run code/check_ch8.py         # or run a single script
uv run pyright                   # checks the type hints
```

Without uv, use Python 3.12 or later and `pip`:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install sympy numpy more-itertools
.venv/bin/python code/check_ch8.py
```

On Windows, write `py` for `python3` and `.venv\Scripts\python` for
`.venv/bin/python`. This installs the newest versions of the packages, not
the ones fixed in `uv.lock`. To run the tests as well, install `pytest` in
the same way and run `.venv/bin/python -m pytest`.

| Script | What it checks |
|---|---|
| `brute.py` | rank distribution of $2\times2\times2$ tensors over $\mathbb F_p$ (Ch. 5) |
| `rank222.py` | rank algorithm for $2\times2\times2$ tensors over $\mathbb F_p$ (Ch. 7) |
| `hardness.py` | the reduction from polynomial equations to tensor rank (Ch. 7) |
| `kruskal.py` | Kruskal's theorem over $\mathbb F_2$, the splitting theorem, Jennrich's algorithm (Ch. 7) |
| `check_examples.py` | the computable items of the "examples and counterexamples" lists, and the table of two tensors in Ch. 9 |
| `check_formulas.py` | Strassen's algorithm, the hyperdeterminant, a complex decomposition |
| `check_elimination.py` | the Segre ideal and the catalecticant by elimination (Ch. 3, 7) |
| `check_typical_ranks.py` | real ranks of random binary cubics (Ch. 6) |
| `comon.py` | Lovitz's tensor, a claimed counterexample to Comon's conjecture (Ch. 6, exercises for §3) |
| `check_ch8.py` | the computations of Chapter 8 |
| `flattenings.py` | cut ranks of tensors with any number of factors |
| `planar_geometry.py` | the gallery of planar configurations and the triangle example (Ch. 8, §§5–6) |
| `moment.py` | moment polytopes of the W and GHZ tensors (Ch. 8, §3) |
| `graphs.py` | independence numbers behind the Shannon capacity (Ch. 8, §4) |
| `capset.py` | small cap sets and the constant in the cap set bound (Ch. 8, §4) |
| `laser.py` | the laser method for the small Coppersmith–Winograd tensors (Ch. 8, §4) |
| `packings.py` | the polynomial packings behind the claimed bound ω ≤ 9/4 (Ch. 8, §8) |

All random choices use fixed seeds.

**Evidence and proof.** An exact computation (SymPy, arithmetic over
$\mathbb F_p$, exhaustive search) proves the particular statement it
checks. A floating-point computation (numerical rank, Monte Carlo,
alternating least squares) is evidence, not proof.

## Checking the proofs and reporting errors

The book has not been peer reviewed, so careful readers are welcome.
[`reviewer-guide.md`](reviewer-guide.md) lists the proofs of Chapters 7
and 8 that matter most, with the steps to watch.
[`proof-checklists.md`](proof-checklists.md) has line-by-line checklists
for three of them. Please report errors, large or small, as an
[issue](https://github.com/tapir442/arithmetic-tensor-geometry/issues),
or write to the address on the copyright page of the book. Please name the
version, which is on the cover.

## Authors and license

By Martin Mayerhofer-Schöpf and Claude (an AI model made by Anthropic). This is
an experimental attempt to understand arithmetic tensor geometry. It has not
been peer reviewed and may contain errors.

License: the book and its LaTeX source are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (file
[`LICENSE`](LICENSE)). The Python scripts in `code/` and `tests/` are under
the MIT License (file [`LICENSE-CODE`](LICENSE-CODE)).
