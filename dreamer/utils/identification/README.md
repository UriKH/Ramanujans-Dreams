# Identification

Finds, for one trajectory, the integer form (p, q) with p·v / q·v → L (v = the walk column, L the target constant),
and its δ. The default engine is LLL; LIReC is an alternative candidate generator of the same pipeline. The flow,
its checks and what each rule rests on are described in `pipeline.py` (module docstring) and in
`docs/ARCHITECTURE.md` §3.

## Directory contents

| file | what |
|---|---|
| `pipeline.py` | `identify(source, constant, settings, cached_forms, eigen)`: walk depths, convergence and frozen checks, column dependences, the form search, the level choice, δ |
| `lattice.py` | LLL relation lattices (single and joint constants, column-only dependences) |
| `scoring.py` | integer scoring of a form on a column (digits, reduced denominator, δ) |
| `significance.py` | the significance rule (excess over chance relations) |
| `eigen.py` | exact Poincaré polynomial, tie test and digit levels (pFq and Meijer-G; any rational step matrix with `force`) |
| `lirec.py` | the LIReC candidate generator |
| `constants.py` | per-worker cache of the target constants at high precision |
| `common_factor.py` | common-factor cells (R95, `COMMON_FACTOR_SEARCH = 'cells'`): same-level forms with a large gcd(P, Q), measured from the column |

## Reasons

`Identification.reason` (stored as `identify_reason`) is one of the `Reason` values in `pipeline.py`:

| reason | meaning |
|---|---|
| `identified` | a form passed every check; δ is read at the held-out depth |
| `rational target` | refused: a rational target admits fake forms |
| `walk failed` | the walk could not be computed (e.g. a pole at the start whose exact limit cannot be decided, `PrefixUndecided`). When the failure is at a pole near the start the handler logs one `start_unwalkable` warning event (R93) with the reason and the nearest start on the ray that walks |
| `frozen walk` | the walk returns the same point at every depth: the columns do not move, or (R90) the start is a pole whose exact limit through it has rank ≤ 1, or the exact walk product has rank ≤ 1 so no column can be read. The handler logs one `frozen_walk` warning event with the pole step(s) or depth, the rank, and the nearest start on the ray that walks, start + k·direction with k ≤ `walk_start.MAX_SUGGEST_STEPS` = 3, checked by a short exact walk of the trajectory's own M(n + k) (R93; the start is never moved) |
| `not converging` | no candidate form converges on the walk's columns |
| `sub-exponential convergence (top eigenvalue tie)` | the top Poincaré roots tie: δ → −1 |
| `no form` | no significant form was found |
| `low precision identification` | no form holds `REQUIRED_DIGITS` within the depth ladder (no p, q or δ) |
| `held-out check failed` | the chosen form failed the check at the held-out (δ) depth |
| `vanishing column entry: identified from the start shifted one step` | identified only after the shifted-start fallback |

## Extending identification

The pipeline does not know the CMF kind. It needs only:

- **a column source** — `source(depths) -> {depth: [exact rational column entries] or None}` (None = the walk failed);
  entries may be sympy Rationals or FLINT `fmpq` (the handler passes a numeric walk's column as `fmpq`, R89).
  The handler (`TrajectoryAttributesHandler._identification`) builds it from any ramanujantools CMF through
  `cmf.trajectory_matrix`; a walk may serve several depths in one pass and continue from a stored product;
- **optionally, exact eigen data** — `EigenInfo(top_tie, unit_levels)`: whether the top characteristic root is
  repeated, and the digit levels per walk step, log10|λ₁/λ_k| for each lower root modulus (ascending).

### A new CMF kind

Any ramanujantools `CMF` works without changes: the handler walks it and the pipeline runs on the column. Without
eigen data the pipeline runs its generic path: no exact tie test, no eigen rungs, no early stop at the top level, no
skipping of the search for a cached form (those need exact levels), and levels are compared by measured rates.

Walk type 2 (the forward product) is converted to walk type 1 on the adjoint CMF only for pFq and Meijer-G formatters
(`dreamer/loading/funcs/walk_type_conversion.py`); other CMF kinds are walked as given.

### Fast eigen data for a CMF kind

`TrajectoryAttributesHandler._eigen_info` returns `EigenInfo` for pFq and Meijer-G (`identification.EIGEN = "auto"`; Meijer-G since R55), using the exact
Poincaré polynomial of `eigen.poincare_polynomial`. To add another kind, return its exact characteristic polynomial of
the trajectory's limit there; `eigen.top_tie` and `eigen.digit_levels` turn it into `EigenInfo`.
`identification.EIGEN = "force"` runs the generic `eigen.poincare_polynomial_from_matrix` (Newton polygon, up to a
dimension bound) for any CMF; `"off"` disables eigen data.

### A new candidate generator (engine)

An engine proposes candidate forms; every candidate then passes the same checks (structure, rank safeguard,
significance, convergence, held-out check, line rule) and the same choice, whatever produced it.

1. In `_Search._generate(weight)`, return `List[JointForm]` — `(q, (p_1, …, p_m))` as integer tuples — for the
   column `self.ic`, the members `self.members` (their `expr`) and the precision `weight` (digits).
2. Add the engine's name to the check at the start of `identify` and to `identification.ENGINE`'s description.
3. Optionally give it its own scalar flow, as `_identify_lirec` does for LIReC.

## Key configurations

The `identification` config section (`dreamer/configs/identification.py`, documented in `dreamer/configs/README.md`):
engine, required digits and where they are counted, depth ladder, δ depth factor, α, the lattice bound, ranking,
line margin, digit margin, congruence calls, common-factor search, LLL backend.

### Where the required digits are counted (R85)

`IdentifySettings.required_digits_at` (`identification.REQUIRED_DIGITS_AT`, default `'delta'`; the dataclass default is
`'fit'`, the behaviour before R85): `'fit'` — the chosen form must hold `required_digits` at the fit depth N; `'delta'`
— at the δ depth round(`delta_depth_factor`·N), measured on the held-out column (the held-out digits the choice already
computes). How each use of `required_digits` follows the mode (`required_digits_depth`, `fit_depth_bar`,
`holds_required` in `pipeline.py`):

| use | `'fit'` | `'delta'` |
|---|---|---|
| ladder step before the held-out walk (no form strong enough) | best form < R at N | best form < R·N/N_δ − `digit_margin` at N |
| ladder step after the choice | chosen form < R at N | chosen form < R on the held-out column (N_δ) |
| "can still reach" (else low precision) | linear digit line to the deepest fit depth ≥ R | the same line to the deepest rung's δ depth ≥ R; at the deepest rung never (the digits measured there are final) |
| required-digits LLL weight (`schedule`) | R | R·N/N_δ − `digit_margin` (R would lie above such a form's LLL window) |
| other rankings / joint targets | fit-column bar R, then the held-out check | fit-column bar as left, then held-out digits ≥ R |
| shard consolidation (`choose_best_delta`, never a tuned copy) | offered form ≥ R at N | ≥ the bar at N, then ≥ R at N_δ |
| reason when nothing is identified | `low precision` when the digits are short | the same; a candidate with the digits that fails the held-out check, the line rule, convergence or δ → `held-out check failed` |
| cached forms (precision hint 2R) | unchanged | unchanged (a precision start, not a bar) |
| LIReC engine | R at N; the call at R digits | the same: LIReC reads δ at N, so N_δ = N |

### Common-factor cells (R95)

`IdentifySettings.common_factor_search` (`identification.COMMON_FACTOR_SEARCH`, config default `'cells'`, user
2026-12-24; the dataclass default is `'off'`). Some trajectories
have two genuine forms in one convergence level; the better one has P = p·a and Q = q·a sharing a large factor, so a
much smaller reduced denominator and a higher δ. The relation lattice returns the *short* members of a level and finds
it only by chance. With `'cells'` the level choice (`_choose_by_level`, after the congruence calls) runs
`common_factor.search_cells`:

1. **Blocks** of the content-free fit column a: lcm(1..N/2); per prime ℓ ≤ N/2 dividing an entry, its largest
   structured power ℓ^e (e from the entries' valuations); consecutive primes > N/2 in blocks of ≈ 200 digits, up to the
   proved cap log10(k·max|a|) + D/(2k−1) (no larger modulus can divide a significant level form's Q).
2. **Structure test** per block (Lemma 1): a reduced kernel vector of a mod M is kept when ζ(k−1)·V_k·((1+√k/2)·‖v‖)^k / M
   < α / tests (the expected number of chance vectors under "a mod M uniform"; union bound over the row's tests, RD's
   `ALPHA`). 2 ≤ kept < k is structure; k ≤ 2 never is.
3. **Cells**: blocks with the same rational span of kept vectors merge; M_cell = the lcm of their moduli.
4. **Gate**: a cell is skipped when c*, the level candidate with the smallest reduced denominator at N, already has
   M_cell | gcd(P*, Q*). (The level choice compares reduced denominators at 1.25·N, so c* is not always its pick.)
5. **Λ** (Lemma 2) = {v in the cell's lattice : v·a ≡ 0 (mod M_cell)} (an r × r kernel LLL), exact column
   dependences dropped (they would project to zero entries); one relation LLL on the projected column b = Λ·a at the
   level's weight, lifted back. The basis is Λ exactly when some entry is invertible mod M_cell; otherwise (the usual
   merged cell) the weighted kernel LLL and the dropped dependences can leave a sublattice of Λ (recall only). Every
   form has content·M_cell | gcd(P, Q).

Every form still goes through `_Search.accept` and the rest of the level choice, so the step only adds candidates; it
cannot create a false form. CMF-independent (no lcm(1..kN) assumption, unlike `modular_lcm_factors`). `'off'` never
enters the module. The knob (and `COMMON_FACTOR_LADDER`, the relation-weight ladder of step 5: low weights first,
off by default: its stop is measured, not proved, safe; the level's weight only) is in `attribute_fingerprints.KEEP_STORED_KNOBS`: changing it does not recompute
stored rows; they keep their form until an explicit rerun (`system.REUSE_POLICY = 'recompute'`). Study and
measurements: `context/investigations/search_speed/r95_highgcd_forms/` (arm `lampc`).

**Deep prime powers** (`COMMON_FACTOR_POWERS`, default `True` with `'cells'`; R95 `lampq`). Some forms share a power
ℓ^e of one small prime far above every entry's valuation (kite: 2^91 193 against entries ≤ 2^43 991), which the
cells (e from the entries' valuations) do not reach. After the level choice, `common_factor.search_prime_powers` looks,
for ℓ = 2, 3, 5, 7 and every prime ≤ N/2 dividing an entry, at Λ_e = {v : v·a ≡ 0 (mod ℓ^e)}:

1. **Start** at ℓ^{e_s} ≥ 10^60 above every entry valuation: Lemma 1 keeps the tiny basis W (else nothing).
2. **Plateau end** (`prime_power_plateaus`): W lies in Λ_e exactly for e ≤ v_ℓ(gcd(W·a)) — one valuation, no search;
   one test just above gives the next tiny vectors (same count: a finite-index tiny sublattice, continue; fewer: the
   end is recorded). Tests after the start run on the projected column W·a (r × r) when the start basis has a clear gap.
3. **Call** at each end, unless the chosen form already shares ℓ^e: one relation LLL in the exact Λ (Lemma 2), every
   form through `accept`.
4. **Never lower:** a returned form replaces the chosen one only with a higher δ at 1.25·N and a reduced denominator
   smaller by more than `DIGIT_MARGIN`, after the same checks (then step 5 on it).

Measured (prototype, 7 sets): 3F2(½) 15/120 rows better (up to +0.18), 4F3(½) 10/100 (+0.13), 3F2(−⅓) wp 1/80, kite
cache 9/61 (+0.67, also after shard consolidation), 0 false; cost 4.8–8.9 % of the row (15.5 % on 3F2(−⅓) type 1,
0.5 % Meijer-G). In `KEEP_STORED_KNOBS` like the cells. Study:
`context/investigations/search_speed/r97_form_choice/r95_prime_power/COST.md`.

## Arithmetic and LLL backend (R89)

- **LLL.** Every lattice reduction goes through `lattice.lll_reduce`: fpylll (default) or python-flint
  `fmpz_mat.lll()` (slower than fpylll with python-flint 0.8 as on Zeus, faster with 0.9), chosen by `identification.LLL_BACKEND`, both with δ = 0.99, η = 0.51 (fpylll's defaults). Both return an
  LLL-reduced basis of the same lattice; the bases can differ, so the backend is a switch and the parity runs are in
  `context/investigations/search_speed/r89_parity` (main checkout).
- **Big integers.** `IntegerColumn` keeps its entries as Python ints and mirrors them as FLINT `fmpz`
  (`fmpz_entries`); `dot`, `from_rationals`, `lint_from_mpf` (cached 10^P), the lattice entries, the significance
  residual, the frozen-walk test and `walk_correct_digits` (`fmpq` instead of `Fraction`) compute in FLINT and return
  Python ints — bit-identical to the pure-Python formulas (`tests/identification/test_fmpz_arithmetic.py`).
- **Walk column.** For a numeric walk the handler's source reads the projection column straight from the FLINT walk
  product (`TrajectoryAttributesHandler._flint_walk_column`, both walk types): no `to_rt` of the whole product, no
  sympy `Rational` round trip; `_effective_walk_values` converts only that column for its other callers. Values are
  equal to the previous sympy route (`tests/test_flint_walk_column.py`).
