# Guide for an independent reader: the proofs of Chapters 7 and 8

*Tensors, Fields, and Algorithms.* Not part of the book. Theorem and page numbers are the printed ones
in version 0.9.3, the PDF of 2 January 2027 (165 pages). Page ranges include the proofs. If your PDF has a different number of pages,
go by the theorem numbers.

**Where to find everything.** The [repository](https://github.com/tapir442/arithmetic-tensor-geometry) contains the
[book as a PDF](Arithmetic-Tensor-Geometry.pdf), the scripts in `code/`, and the [checklists](proof-checklists.md). The
[README](README.md) says how to run the scripts. You do not need them to check the proofs.

Thank you for reading. This guide says which proofs matter most, what each one rests on, and at which step a mistake would do
the most damage. If you have little time, read group A only.

**What has been checked so far.** Claude, the AI system that is also a co-author of the book, reread the proofs and found no gap, and the scripts in `code/` test
many statements in small cases. Neither replaces a reading by a mathematician. That is what we ask of you.

**What we do not ask.** The research claims of 2026 (last section) are not proved in the book. You need not referee them, only check that
no proved result uses them.

## Order of reading

| | Result | Page | Rests on | If the proof fails |
|---|---|---|---|---|
| **A1** | Prop. 7.3.1, Lemma 7.3.2, Thm. 7.3.3, Cor. 7.3.4: rank is as hard as solving equations | 56–59 | NP-completeness of 3-colouring (cited), for the corollary only | The theorem is published (Shitov; Schaefer–Štefankovič), so the result stands, but not our proof |
| **A2** | Lemma 7.5.4, Thm. 7.5.5, Thm. 7.5.3: Kruskal by splitting | 63–64 | nothing beyond linear algebra | Same: Kruskal and Lovitz–Petrov are published. Cor. 7.5.6 on fields of definition uses it |
| **A3** | Thm. 8.6.4: rank under two errors | 101–102 | nothing beyond linear algebra | **The source is an unrefereed preprint**, so our proof is the main support |
| **A4** | Prop. 8.7.2: the matrix case of the adelic comparison | 108 | Smith normal form, Hadamard's inequality | **As for A3** |
| **B1** | Lemma 8.4.3, Thm. 8.4.5: hashing and the laser method | 85–86 | Salem–Spencer (cited); Thm. 8.4.2 | Classical results; ω < 2.404 stands |
| **B2** | Thms. 8.3.8, 8.4.2, 8.4.8: additivity, tau theorem, barrier | 82–88 | Strassen's duality theorem 8.3.2 (cited) | Published results |
| **B3** | Props. 8.5.2–8.5.4: cut ranks and the geometric cost | 94–96 | nothing beyond basic probability | The comparison with cut ranks in §6 loses its basis |
| **C** | Prop. 8.3.4, Cor. 8.3.5: moment polytopes | 79–80 | convexity of the moment polytope (cited) | Only the bounds for W and G are affected |
| **C** | Prop. 8.4.13, Thm. 8.4.14: slice rank and cap sets | 90–91 | nothing | Classical result |

A3 and A4 come early although they are short, because no refereed paper stands behind them.

Line-by-line checklists for A1, for the lemma in A2 and for the lemma in B1 are in `proof-checklists.md`.

## The steps to watch

### A1. Hardness of rank
1. **Prop. 7.3.1, "≥".** One choice of c₁,…,c_m must cancel *m* coefficients at the same time. This needs an invertible m×m block of (γ_is).
2. **Lemma 7.3.2, the auxiliary points.** Every star is a separate unknown. The four numbers u, v, d, ρ may be called equal only
   after the three auxiliary points have forced it.
3. **Lemma 7.3.2, no unwanted completions.** A completion of rank 3 must satisfy P = LQ in *every* entry, and the free entries must impose nothing.
4. **Every field at once.** The tensor must not depend on k, and nothing may use characteristic ≠ 2 or a large field.
5. **Cor. 7.3.4.** Sums of three variables and products equal to 0 must first be rewritten in the three allowed forms.

### A2. Kruskal's theorem
1. **Lemma 7.5.4, the claim L ∩ U_P ≠ 0.** This is the only place where connectedness is used, and the heart of the proof.
2. **Lemma 7.5.4, the induction.** It must hold for all families with smaller dim V_I, since it is applied to parts of a different family.
3. **Thm. 7.5.3, "the sum over each part is zero".** This needs the spans of the parts to form a direct sum.
4. **Thm. 7.5.3, the four cases.** The left side must be at least 2p + 2 in each. The case with two k-ranks below p uses κ_A ≤ r.
5. **Thm. 7.5.3, the final count.** Parts with p′ > p are excluded only because q ≤ r.

### A3. Rank under two errors
1. **Step 1.** For v in ker B, Ev = v. Then dim ker B = ‖EΠ‖² ≤ ‖E‖². The matrix E need not be symmetric.
2. **Step 2, the expansion.** Terms with more than R = rk Z rows from Z vanish. The others are integer multiples of 2^(q(s−j)−bj) with
   j ≤ R. The smallest exponent must be the one at j = R.
   *Steps 3 and 4 were sharpened on 1 January 2027, after Feng (2026). The PDF of 31 December has an older version.*
3. **Step 3.** With P the projection onto the orthogonal complement of ker B, is ‖E‖² = (r−s) + ‖P−B‖²? Then ‖P−B‖² ≤ ε²s needs s ≤ r,
   and passing from B to the submatrix must not increase the norm.
4. **Step 4.** Replacing s by (1−ε²)r needs a positive numerator, which holds because q ≥ 1 and ε < 1.
5. **The remark after the theorem** passes from the identity matrix to products of shared indices, in words only. Is that enough?
6. **After Cor. 8.6.6 (p. 104),** the text says that 3n/2 + o(n) bits of wire are enough. This is new since 31 December. It uses only
   Strassen's theorem that M_⟨2⟩ has asymptotic subrank 4 (cited), not the unproved Thm. 8.6.5.
7. **After Thm. 8.6.5 (p. 103),** the paragraph "Where α and β come from" proves the two cutoffs in tensor powers. This is new in version 0.9.3.
   Check that the terms with many factors L are split off *before* Z and G are separated, and that the entries of L lie in 2^(−b)ℤ.
   The paragraph after it only explains the other terms of the theorem and is marked as not a proof.

### A4. The matrix case of the adelic comparison
1. **Jensen's inequality.** The direction, and that the average is over all r invariants, including those not divisible by p.
2. **The product formula.** The sum over p of log|d₁⋯d_r|_p⁻¹ equals log|d₁⋯d_r|.
3. **From a minor to the norm.** d₁⋯d_r divides every r×r minor. Hadamard and the mean inequality then give ‖T‖_F^r, and the factor r must cancel.

### B1. Hashing and the laser method
1. **Pairs sharing a set.** The probability |S|/M³ needs three independent linear forms, separately for a shared A, B and C.
2. **The last step of the lemma.** Only sets from *isolated* partitions may be kept.
3. **Thm. 8.4.5.** The kept blocks must form a direct sum of K copies of M_⟨q^N⟩. The bound on the asymptotic rank of T_q uses
   that asymptotic rank is at most border rank when k is infinite. Step 1 of the laser method proves this by interpolation: check that the degree
   grows only linearly in n.

### B2. Consequences of duality
1. **Attained extrema.** All three proofs use a spectral point that *attains* the asymptotic rank or subrank. Theorem 8.3.2 is quoted with
   max and min. Is the quotation right, in particular the min for the subrank?
2. **Thm. 8.3.8.** From (b) to (c), the argument with products needs positive values.
3. **Thm. 8.4.8.** Two *different* spectral points are used, one for each relation.

### B3. The geometric cost
1. **Prop. 8.5.3, collinear points.** The hull is then a segment, which the proof counts as a polygon with two equal edges.
2. **Prop. 8.5.4.** For directions g and thresholds t with an empty side, the integrand must be 0.

### C
1. **Prop. 8.3.4.** The five points listed must be *all* corners of the set in (a).
2. **Prop. 8.4.13.** The vector h with many nonzero coordinates must exist over every field, also over F₂.
3. **Thm. 8.4.14.** After Step 3 the bound is 3cⁿ. Only Step 4 removes the 3.

## Research claims: check only that nothing proved depends on them

The book does not prove these: Thm. 8.3.6 (connectedness), Thm. 8.6.1 (planar spectral functionals), Thm. 8.6.5 (two-error bound), and the
transfer and adelic comparison theorems of §7. Cors. 8.6.6 and 8.6.7 and the case of ℚ(√2) in §7 (p. 106) are proved, but only *assuming* Thm. 8.6.5. The picture
"What depends on what" at the start of Chapter 8 shows the dependencies. Please tell us if

- a result marked "proved here" uses one of them, or
- the text anywhere makes a claim sound like a theorem.

Two passages were added on 1 January 2027. If you know the
literature, please tell us whether the book describes it fairly:

- **Comon's conjecture** (Chapter 6, exercises for §3, pp. 50–51). The book reports counterexamples over ℂ claimed by Shitov (2024) and Lovitz (2026), both in preprints. It knows
  Shitov's claim only through Lovitz's paper. Claude read Lovitz's proof and found no gap, and `code/comon.py` checks the two decompositions and
  Theorem 4.2 there. What a computation cannot replace is Theorem 3.2 of that paper, in particular Lemmas 3.5 and 3.7. A second reading would help.
- **The exponent ω = 9/4** (Chapter 8, §8, pp. 111–113). The book says that the upper bound has been proved again by other authors, and that it knows
  no independent proof of the lower bound. It also reports Sun's contrary claim ω = 2 (p. 113). Claude read Pass's proof and found no gap, and `code/packings.py` tests its building blocks in
  small cases. The book explains the idea on p. 111. A second reading would help, above all of Lemmas 3.4 and 4.2 and Theorem 4.3 of that paper. We have not checked
  the proof of Doğan, Lysikov, Sakabe and Walter.

## What to send back

For each result: **correct**, **correct after a small repair**, **gap**, or **not read**. For a gap, please give the step and, if you can, the smallest
example where it fails. Please also say which cited theorems you know to be quoted correctly. A short list is enough.

Please open an [issue](https://github.com/tapir442/arithmetic-tensor-geometry/issues) in the repository, or write to the address on the
copyright page of the book. Issues are public, so use email if you prefer a private reply. Please name the version of your PDF, which is on the cover.
