# Persistent Recourse: Topology-Constrained Counterfactual Explanations

Code for the AAAI-27 paper

> **Persistent Recourse: Topology-Constrained Counterfactual Explanations**  
> Sita Bissu, Navnit Kumar Yadav, Aparna Mehra, Sandeep Kumar  
> *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)*

**PHCR** (Persistent Homology-Constrained Recourse) restricts counterfactuals to the
persistent topological support of favourable training examples. That support,
S_ε, is computed with persistent homology on a distance-to-measure (DTM)
weighted-Rips filtration. **RPHCR** further restricts recourse to a DTM-defined deep
core of the support, for robustness under distribution shift.

---

## Installation

Python ≥ 3.9.

```bash
pip install -r requirements.txt
```

`gudhi` provides the DTM-Rips filtration and persistence. `torch` is needed only
for the GenRe baseline (`genre_baseline.py`).

## Data

| Dataset | How to obtain | File expected in the repository root |
|---|---|---|
| Adult Income | Downloaded automatically from OpenML by `preprocess.py` | — |
| FICO HELOC | FICO Explainable ML Challenge data (also mirrored on Kaggle) | `HelocData.csv` (or `heloc.csv`, `heloc_dataset_v1.csv`) |
| Give Me Some Credit (GMC) | Kaggle competition "Give Me Some Credit", file `cs-training.csv` | `cs-training.csv` (or `CreditScoring.csv`) |

The raw HELOC and GMC files are not redistributed here because of their licences.

Then preprocess each dataset once. This writes `processed_{dataset}.npz`:

```bash
python preprocess.py --dataset adult
python preprocess.py --dataset heloc
python preprocess.py --dataset gmc
```

## Quick start

```bash
# Table 2 on HELOC (10 seeds)
python main_table_seed_variance.py --dataset heloc --n-seeds 10

# everything in the main paper
bash run_paper.sh

# the additional experiments of the camera-ready version
bash run_revision.sh
```

Every script writes its CSV outputs to the working directory. The outputs we
obtained are stored in `results/` (see below).

## Method in brief (`phcr_core.py`)

1. **Subsample and project.** Draw `n_sub = 300` favourable training points (true label 1) and apply PCA to 10 dimensions.
2. **DTM.** Compute w_v with mass m = 0.10, i.e. k = ⌈m·n_sub⌉ neighbours, including the point itself.
3. **Filtration.** Build GUDHI's `DTMRipsComplex`, the weighted Rips filtration with p = 1, up to triangles:
   - vertex: 2 w_v
   - edge: max(2w_i, 2w_j, d_ij + w_i + w_j)
   - triangle: maximum of its edges
4. **Persistence.** Compute persistence pairs under the canonical simplex order (entry time, then dimension, then lexicographic vertex tuple).
5. **Persistent support.** In each degree i, keep pairs with persistence ≥ η · (max persistence in degree i), with η = 0.05. S_ε is the simplicial closure of the kept pairs.
6. **Recourse.**
   - **PHCR:** the nearest support vertex accepted by the deployed classifier.
   - **RPHCR (Algorithm 1):** the nearest accepted vertex whose DTM is ≤ the α-quantile (α = 0.5). If no such vertex exists, it falls back to PHCR.

The defaults (`N_SUB`, `PCA_DIM`, `MASS`, `MIN_PERS_FRAC`) are module constants in `phcr_core.py`.

**Shift protocol.** For each dataset, PRESENT is the top fraction of one feature and FUTURE is the rest:

| Dataset | Split feature | PRESENT fraction |
|---|---|---|
| Adult | age | 80% |
| HELOC | x10 | 50% |
| GMC | age | 80% |

Recourse uses PRESENT only. Future validity (M2) and plausibility (TopoPlaus, k-NN, Isolation Forest, LOF) are evaluated on FUTURE.

## Repository map

### Shared code

| File | Contents |
|---|---|
| `phcr_core.py` | Persistent support, shift split, M2 ensemble, Naive / FACE / PHCR / RPHCR |
| `baselines.py` | AR, ROAR, G-DiRRAc |
| `preprocess.py` | Dataset cleaning and encoding |

### Main paper

| Script | Produces |
|---|---|
| `main_table_seed_variance.py` | Table 2 and the per-dataset appendix tables (10 seeds) |
| `real_split_plausibility.py` | Single-seed reference run of the same pipeline |
| `epsilon_sensitivity.py` | Sensitivity to the persistence threshold η |
| `sensitivity_and_seeds.py` | Seed variance; sensitivity to n_sub, DTM mass, PCA dimension and α |
| `model_family_shift.py` | Transfer to retrained LR / RF / GBM / MLP |
| `runtime.py` | Set-up and per-query runtime |
| `simplex_interior.py` | Vertex vs simplex-interior projection |
| `pareto_real_split.py` | Cost-matched comparison with ROAR / G-DiRRAc |
| `independent_plausibility.py` | k-NN / LOF / Isolation Forest / KDE plausibility and their agreement with TopoPlaus |
| `figure1_phcr_teaser.py`, `s_epsilon_demo.py`, `phcr_recourse_demo.py` | Figure 1 and illustrative toy examples |

### Additional experiments (camera-ready)

| Script | Question it answers |
|---|---|
| `ph_ablation.py` | Persistence vs DTM-only, matched-subsample Naive, LOF / KDE cores, size-matched random and DTM-deepest supports; PROBE-style baseline |
| `full_cloud_check.py` | The RPHCR depth core computed on the full favourable cloud instead of 300 points |
| `capped_interior.py` | Continuous recourse on the scale-capped support, with integer / one-hot rounding |
| `synthetic_ring.py` | Controlled 2-D ring with a data-free hole: published, capped and snapshot supports vs DTM sub-level sets, AR, ROAR and Naive |
| `semisynthetic_gmc.py` | Real GMC covariates (age, income) with induced labels of known topology (two separated groups; ring). Includes per-component depth |
| `face_controlled.py` | FACE on the same controlled setups |
| `shift_robustness.py` | New shift designs (second split feature; random direction per seed) and an empirical check of the Theorem 2(ii) depth certificate |
| `actionable_adult.py` | Immutable / monotone constraints on Adult as a candidate filter |
| `confidence_variants.py` | Retrieval methods restricted to h(x) > γ; α sweep (cost–validity curve) |
| `genre_baseline.py` | GenRe (Garg et al., ICLR 2025), ported from the authors' code and run in our protocol |

## Stored results (`results/`)

- **`results/paper/`** — outputs behind the tables of the main paper.
- **`results/revision/`** — outputs of the additional experiments. Notes:
  - **`synthetic_ring_*`:** run with default settings. The `_m002` files use `--mass 0.02`.
  - **`semisynthetic_gmc_*_two_routes`:** the two-group scenario. To regenerate the ring scenario, run `python semisynthetic_gmc.py --isolate-seeds --scenarios ring`.
  - **`shift_robustness_*`, `confidence_variants_*`, `genre_baseline_*`:** computed with `--no-persistence`. This option sets S_ε to the whole 300-point sample, which is exactly what S_ε keeps at η = 0.05, so the `orig` rows reproduce Table 2. Without the flag, the scripts build S_ε with GUDHI.
  - **`genre_baseline_*_cpu`:** a 4 + 4-layer transformer trained on CPU (lr 1e-3; 200 epochs on HELOC, 30 on GMC; best validation epoch kept). The authors use 16 + 16 layers, lr 1e-4 and 2,000 epochs on a GPU. Use `--layers 16 --lr 1e-4 --epochs 2000 --device cuda` to reproduce their setting.
- **`figures/`** — illustrations from the controlled studies.

Pass `--isolate-seeds` to run each seed in its own process. GUDHI's native persistence code can occasionally crash on a particular subsample, and isolation means only that seed is lost.

## Citation

```bibtex
@inproceedings{bissu2027persistent,
  title     = {Persistent Recourse: Topology-Constrained Counterfactual Explanations},
  author    = {Bissu, Sita and Yadav, Navnit Kumar and Mehra, Aparna and Kumar, Sandeep},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT (see `LICENSE`).
