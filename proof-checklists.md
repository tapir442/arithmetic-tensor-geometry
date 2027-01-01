# Checklists for the three proofs

Working notes for an independent check of the three proofs that the preface singles out.
Not part of the book. Numbers are those of version 0.9.1+, the PDF of 1 January 2027 (161 pages).

How to use them: read the proof first and mark where you hesitate. Then go through the list. Each item says
what to verify; "Trap" says what would go wrong if the step were false. The points under
"Already tested" were checked by `code/verify_proofs.py` in small cases only.

---

## 1. The splitting lemma (Lemma 7.5.4)

**Claim.** If the family aᵢ⊗bᵢ is connected, its span has dimension at least dim U_I + dim V_I − 1.

- [ ] **Definition.** "Connected" is about the tensors xᵢ = aᵢ⊗bᵢ, not about the aᵢ or the bᵢ. Repeated and
      proportional terms are allowed. The splitting into connected parts gives a direct sum.
- [ ] **Base case, dim V_I = 1.** All bᵢ are parallel, so the span is U_I⊗b, and both sides equal dim U_I.
- [ ] **What the induction is over.** It is over dim V_I, for *all* families at once. This is needed because it is
      applied to the parts P₁,…,P_m of a different family, the one in U⊗(V/⟨b⟩).
- [ ] **The parts are legitimate input.** For i outside I₀ the vector b̄ᵢ is nonzero, the parts are connected by
      construction, and every dim V̄_P is at most dim V_I − 1.
- [ ] **Sum over the parts, equation (7.5.2).** The spaces V̄_P together span a space of dimension dim V_I − 1, so the *sum* of their
      dimensions is at least that. They need not be independent. Trap: reading "≥" as "=".
- [ ] **The kernel.** The kernel of U⊗V → U⊗(V/⟨b⟩) is U⊗b. So the kernel on X_I is L⊗b, with L as defined, and
      dim X_I = dim L + dim X̄.
- [ ] **The key claim, L ∩ U_P ≠ 0.** Check each step:
  - P ≠ I, because I₀ is not empty.
  - Connectedness gives z ≠ 0 in X_P ∩ X_{I∖P}. This is the only place where the hypothesis is used.
  - The image of z is 0, because the image of X_{I∖P} is the sum of the *other* parts (I₀ contributes nothing).
  - So z = u⊗b, and z ∈ U_P⊗V forces u ∈ U_P.
- [ ] **Counting dim U_I.** Start with L and add the U_P one at a time. Each step adds at most dim U_P − 1, since the
      space already contains L. The U_P need *not* be independent modulo L.
- [ ] **L and the U_P span U_I.** For i in I₀, aᵢ⊗bᵢ is a multiple of aᵢ⊗b, so aᵢ ∈ L.
- [ ] **Use in Theorem 7.5.5.** The lemma is applied twice, the second time to aᵢ⊗(bᵢ⊗cᵢ). Check that the family
      (bᵢ⊗cᵢ) is connected if (aᵢ⊗bᵢ⊗cᵢ) is.

**By hand.** Over ℚ take e₁⊗e₁, e₂⊗e₂, (e₁+e₂)⊗(e₁+e₂), (e₁−e₂)⊗(e₁−e₂). The only relation, up to a factor, uses all four, so the
family is connected. With b = e₁: I₀ = {1}, one part of three terms, dim X̄ = 2, L = ⟨e₁⟩. The span has dimension 1 + 2 = 3 = 2 + 2 − 1. Without the
fourth term the family splits completely, and the lemma says nothing.

**Already tested.** All small families over F₂, and random families over F₂ and F₃. Not tested: large formats, infinite fields.

---

## 2. The encoding of equations (Lemma 7.3.2 and Theorem 7.3.3)

**Claim.** A system of equations x = 1, x + y = z, xy = z becomes a tensor T and a number r with rank_k T = r
exactly when the system has a solution in k.

- [ ] **Proposition 7.3.1 first.** The theorem rests on it. In "≥", the cᵢ cancel m of the r coefficients at once. This needs an invertible
      m×m block of (γ_is), which exists because E₁,…,E_m are linearly independent.
- [ ] **Rank 3 means Z = LQ.** Clear the lower left block of (I₃ Q; L Z) with the rows of I₃. What remains is Z − LQ, so the rank is 3
      exactly when Z = LQ.
- [ ] **Stars are independent.** The proposition lets every star take its own value. So nothing may be assumed equal unless the
      incidences force it. Trap: treating the four stars of one variable as "x".
- [ ] **The three auxiliary points.** Start with U_x : X = u, V_x : Y = v, D_x : X+Y = d, R_x : Y = ρX, four unknowns. Then
      (∗,0) on U_x and D_x gives u = d; (0,∗) on D_x and V_x gives d = v; (1,∗) on V_x and R_x gives v = ρ.
- [ ] **The two equations.** x+y = z: the common point of U_x and V_y is (x,y), and D_z says x+y = z. xy = z: the common point of U_y and V_z is
      (y,z), and R_x says z = xy. Check the order of the letters in the second one.
- [ ] **Repeated variables.** z+z = z uses U_z, V_z, D_z and gives z = 0. x·x = z uses U_x, V_z, R_x.
- [ ] **Both directions.** A solution gives a completion of rank 3: fill the stars of L and Q, and *define* the free entries of the block as LQ. A completion of
      rank 3 gives a solution.
- [ ] **No division, no special characteristic.** The patterns contain only 0, 1, −1. In characteristic 2, −1 = 1, and the incidences still
      say the same. The theorem claims one tensor for *all* fields, so nothing may depend on k.
- [ ] **Lower bound.** Every completion contains I₃, so rank_k T ≥ m + 3 always.
- [ ] **Corollary 7.3.4.** The sum of three variables and the products "= 0" must first be split into the three allowed forms. In a field, a product is 0 only if a factor
      is 0; this is where "field" is used.
- [ ] **Size.** The number of lines is 4 per variable, the number of points 3 per variable plus 1 per equation, so T has polynomial size.

**By hand.** For x² + 1 = 0 use u = 1, x·x = s, s + u = z, z + z = z. Four variables and three points for equations give 16 lines and
15 points. The stars: 15 in L (one of the 16 is fixed by u = 1), 12 + 6 in Q, and 16·15 − 24 − 9 = 207 in the block. So m = 240, T has format 19×18×241 and
r = 243, as the book says after the theorem.

**Already tested.** For several small systems the script finds all rank three completions over F₂, F₃, F₅ and F₇, and compares them with
the solutions.

---

## 3. The hashing argument (Lemma 8.4.3)

**Claim.** One can choose 2^(3N·h(1/3) − o(N)) partitions (A_j,B_j,C_j) of {1,…,3N} into N-sets such that no mixed triple is a partition.

- [ ] **Salem–Spencer.** Taken from the literature. Check that it gives the set S for *every* M, inside {0,…,⌊(M−1)/2⌋}.
- [ ] **No solutions modulo M.** For x, y, z in S both x+y and 2z are less than M, so x+y ≡ 2z means x+y = 2z.
- [ ] **x + y = 2z forces x = y = z.** The property of S excludes three *different* numbers. If two of them are equal, so is the third.
- [ ] **Dividing by 2.** z_C contains ½, so M must be odd.
- [ ] **The identity.** For a partition, A ∪ B is the complement of C, so x_A + y_B = 2z_C.
- [ ] **One partition survives with probability |S|/M².** x_A and y_B are independent and uniform. If both equal s ∈ S, then z_C = s
      automatically. Trap: using a third independent condition.
- [ ] **Two partitions sharing a set survive with probability |S|/M³.** All hash values equal the hash s of the shared set. Check the three cases
      separately:
  - shared A: x_A, y_B, y_B′. The coefficient of w₀, then an index in B∖B′.
  - shared B: x_A, x_A′, y_B. Only y_B contains w₀.
  - shared C: x_A, x_A′, z_C. Only z_C contains w₀. Then y_B and y_B′ are determined.
- [ ] **Number of pairs.** Each set lies in D partitions. For each of the three kinds there are L(D−1)/2 unordered pairs, together less than 3LD/2.
      Two different partitions cannot share two sets.
- [ ] **The factor 2.** A bad pair can spoil both of its partitions. So the expected number of isolated ones is at least
      (survivors) − 2·(bad pairs).
- [ ] **The constants.** M ≥ 6D gives 1 − 3D/M ≥ ½. M ≤ 12D and L = C(3N,N)·D give the factor 1/24. A prime between 6D and 12D exists by Bertrand.
- [ ] **The last step.** Only sets that occur in isolated partitions are kept. A mixed partition of kept sets has three surviving sets, so it survives, and it shares a set
      with an isolated one, so it *is* that one. Trap: keeping all surviving sets.
- [ ] **Asymptotics.** M is at most 2^(O(N)), so |S|/M = M^(−o(1)) = 2^(−o(N)). And C(3N,N) = 2^(3N·h(1/3) − O(log N)).

**By hand.** N = 1: there are L = 6 partitions, and D = 2. The two partitions ({1},{2},{3}) and ({2},{3},{1}) work: none of the six mixed triples is
a partition. Adding ({3},{1},{2}) fails, because then {1}, {3}, {2} is a mixed partition.

**Already tested.** The identities, the independence and the number of pairs for N ≤ 3, and runs of the whole construction. The
statement as N → ∞ cannot be tested this way.

---

## If you find something

Note the item and the smallest case where it fails. The end of [`reviewer-guide.md`](reviewer-guide.md) says where to send it. A real gap in list 1 would affect Kruskal's theorem and Corollary 7.5.6 on
fields of definition; in list 2, NP-hardness and the remarks on rank over ℚ; in list 3, the bound ω < 2.404 and the asymptotic subrank of W. The
first two and the bound for ω are published theorems, so there the *results* would stand even if our proof did not.
