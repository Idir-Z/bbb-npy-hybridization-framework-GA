# NPY2R Peptide Design: Genetic Algorithm, NSGA-II and Bandit-Driven Operators

Metaheuristics project. Starting from peptides that bind the **NPY2R** receptor, we evolve new sequences that are also **likely to cross the blood-brain barrier (BBB)**, using three experiments of increasing sophistication:

1. a **simple genetic algorithm** (weighted-sum fitness),
2. **NSGA-II** (multi-objective, Pareto front),
3. a **multi-armed bandit** (reinforcement learning) that learns which genetic operator to use.

Notebook: `Projet_IA_GEN_NPY2R_GA_bandit.ipynb` (written for Google Colab, run the cells in order).

---

## 1. Datasets

| Dataset | Content | Role |
|---|---|---|
| **NPY2R peptides CSV** (`gtopdb_npy2r_peptides.csv`) | Known NPY2R ligands from the Guide to Pharmacology (NPY, PYY and fragments). **Only 5 usable sequences** after cleaning. | Starting population of every algorithm. Reference set for the binding proxy `f2`. |
| **BBB peptides** (`pos_train.fasta`, `D1_neg_train.fasta`, B3Pred benchmark) | **153 BBB+** and **193 BBB-** peptides (training split only; validation and test data are left untouched). | Trained the BBB evaluator. Reference set for novelty `f3`. Source of the physico-chemical windows. Parent pool for the `cross_bbb` operator. |

Cleaning rule (`clean`): only the 20 standard amino acids, length 8 to 50, no duplicates.

**Limit:** with 5 starting peptides, the search stays in the neighbourhood of the NPY family.

---

## 2. Scoring with the classifier from the IAG module

The BBB score does **not** come from a new model. It reuses the classifier built in the TP of the IAG module, saved as `evaluators.joblib`:

- a **random forest** on 1-mer and 2-mer amino-acid frequencies (normalised by length) with its fitted `CountVectorizer`;
- `bbb_score(seq)` returns **P(BBB+ | seq)**.

Sanity check on the data: mean P(BBB+) is **0.75** for real BBB+ peptides, **0.26** for real BBB- ones and **0.81** for the NPY2R peptides, so the evaluator separates the classes.

### Objectives (all in [0, 1], all maximised)

| | Meaning | Computation |
|---|---|---|
| `f1` | BBB crossing | P(BBB+) from the IAG random forest |
| `f2` | NPY2R binding **(proxy)** | 2-mer/3-mer profile similarity to the closest known NPY2R peptide |
| `f3` | Novelty | 1 minus similarity to the closest BBB training peptide |

### Constraints

- Hard (enforced by `repair`): length 8 to 50, 20-letter alphabet, no homopolymer run longer than 3.
- Soft (penalty): net charge, hydrophobicity (Kyte-Doolittle) and molecular weight inside windows derived from the BBB+ peptides.

**Weighted fitness (simple GA):** `F = 0.5·f1 + 0.3·f2 + 0.2·f3 − 5·violation`

---

## 3. The three experiments

All variants share the same encoding (the amino-acid string), start population, `crossover`, `mutate`, `repair` and budget (100 peptides).

### Experiment 1: Simple GA (Part 2)

Tournament selection (k=3), one-point crossover (p=0.8), 4% substitution plus occasional indel, 2 elites, 60 generations. It optimises the single number `F`, so the weights decide the answer in advance.

Result (seed 0): best F = **0.829**, 14 non-dominated peptides, hypervolume **0.604**. The top designs gain novelty (f3: 0.34 → 0.82) and BBB score (f1: 0.81 → 0.84) but lose similarity to NPY2R (f2: 1.00 → 0.73).

### Experiment 2: NSGA-II (Part 3)

Replaces the weighted sum with **Pareto dominance**: non-dominated sorting, crowding distance, constrained domination for the windows, and elitist survival over parents plus children. The output is a **Pareto front** of trade-offs instead of one peptide.

Result (seed 0): **100** non-dominated peptides, hypervolume **0.752** (vs 0.604), best f1 0.925, f2 1.00, f3 0.896. The cost is a slightly lower best F (0.809 vs 0.829), which is expected since the simple GA optimises exactly that number.

### Experiment 3: Bandit for operator selection, reinforcement learning (Part 4)

A single-state multi-armed bandit chooses, for each child, one of **6 operators** (the arms): `sub_light`, `sub_heavy`, `indel`, `cross_peer`, `cross_bbb`, `cross_npy`.

- **Reward:** 1 if the child beats its best parent in F (GA), or is new and lands on the first Pareto front (NSGA-II).
- **Policy:** discounted Thompson sampling (Beta beliefs, γ = 0.85, 5% forced exploration).
- **Control:** each algorithm runs in 3 versions: original, six operators chosen **uniformly at random**, and six operators chosen **by the bandit**. Only bandit vs random shows what learning adds.
- **Protocol:** 300 generations, 5 seeds per variant, Mann-Whitney U test on final hypervolume.

| Variant | Hypervolume (mean ± std) | Best f1 | Best f3 |
|---|---|---|---|
| GA | 0.617 ± 0.027 | 0.874 | 0.852 |
| GA + random operators | 0.665 ± 0.024 | 0.877 | 0.827 |
| GA + bandit | 0.680 ± 0.021 | 0.871 | 0.833 |
| NSGA-II | 0.755 ± 0.007 | 0.943 | 0.914 |
| NSGA-II + random operators | 0.765 ± 0.004 | 0.973 | 0.912 |
| NSGA-II + bandit | 0.759 ± 0.009 | 0.968 | 0.927 |

Statistical tests (final hypervolume):

| Comparison | p-value |
|---|---|
| GA + bandit vs GA | **0.008** |
| GA + bandit vs GA + random operators | 0.548 |
| NSGA-II + bandit vs NSGA-II + random operators | 0.548 |
| NSGA-II + bandit vs NSGA-II | 0.421 |

What the bandit learned: it relies heavily on **`indel`** (39% of children for the GA, 78% for NSGA-II), with `cross_peer` and `cross_npy` as secondary choices. `cross_bbb` is rarely useful (success rate under 1% in the GA).

---

## 4. Main conclusions

- **NSGA-II beats the simple GA** on hypervolume (about 0.76 vs 0.62) and returns a diverse front, with no weights to tune.
- **More operators help the GA** (0.617 → 0.665/0.680, p = 0.008 for the bandit version), but **the bandit is not significantly better than random operator choice** (p = 0.548 for both algorithms). With 5 seeds the test is weak, so this reads as "not shown", not "no effect".
- For NSGA-II, the three versions are close, so the choice of algorithm matters more than the choice of operator.

## 5. Limits

- `f2` is a **similarity score, not a measured affinity**. No result here shows that a design binds NPY2R.
- `f1` only means "looks like the BBB+ training peptides". The GA can exploit the classifier's weaknesses. A second independent evaluator (for example the ESM-2 model from the earlier notebook) would be a good check.
- Very small NPY2R seed set (5 peptides). A toxicity/haemolysis filter is not implemented.

## 6. Outputs

`npy2r_ga_designs.csv` (top GA designs), `npy2r_nsga2_front.csv` (NSGA-II front), `npy2r_bandit_runs.csv` (all runs of Part 4), plus the convergence, hypervolume, objective-space and operator-share plots.

## 7. Run it

1. Put the BBB FASTA files in `MyDrive/IAG` on Drive, and `gtopdb_npy2r_peptides.csv` and `evaluators.joblib` in the Colab file system.
2. Run all cells in order. Part 4 takes about 30 s per run (6 variants × 5 seeds ≈ 15 min).
3. Dependencies: `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`.