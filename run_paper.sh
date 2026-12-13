#!/bin/bash
# Reproduce the tables and figures of the main paper.
# Adult is downloaded automatically; HELOC and GMC need the raw CSVs in this
# directory (see README.md, "Data").
set -e

for d in adult heloc gmc; do
    python preprocess.py --dataset "$d"
done

for d in adult heloc gmc; do
    echo "=== $d ==="
    python main_table_seed_variance.py --dataset "$d" --n-seeds 10 --isolate-seeds   # Table 2 (+ appendix tables)
    python real_split_plausibility.py  --dataset "$d"                                 # single-seed reference run
    python epsilon_sensitivity.py      --dataset "$d" --n-seeds 10 --isolate-seeds   # eta sensitivity
    python model_family_shift.py       --dataset "$d"                                 # model-family transfer
    python runtime.py                  --dataset "$d"                                 # runtime
    python simplex_interior.py         --dataset "$d" $( [ "$d" != "heloc" ] && echo --max-rejected 200 )
    python sensitivity_and_seeds.py    --dataset "$d" --n-seeds 10 --isolate-seeds   # n_sub / mass / PCA / alpha
    python pareto_real_split.py        --dataset "$d"                                 # cost-matched comparison
    python independent_plausibility.py --dataset "$d"                                 # k-NN / LOF / IsoF / KDE
done

python figure1_phcr_teaser.py
python s_epsilon_demo.py
python phcr_recourse_demo.py
