#!/bin/bash
# Additional experiments added in the camera-ready version (ablations, full-cloud
# depth core, controlled synthetic / semi-synthetic studies, new shift designs,
# actionability, PROBE and GenRe baselines). Run run_paper.sh (or at least
# preprocess.py) first.
set -e

for d in adult heloc gmc; do
    echo "=== $d ==="
    iso=$( [ "$d" != "heloc" ] && echo --isolate-seeds )
    python ph_ablation.py         --dataset "$d" --n-seeds 10 $iso $( [ "$d" = "gmc" ] && echo --max-rejected 1000 )
    python full_cloud_check.py    --dataset "$d" --n-seeds 10 $iso
    python capped_interior.py     --dataset "$d" --n-seeds 5  $iso
    for g in orig feature2 randdir; do
        python shift_robustness.py --dataset "$d" --design "$g" --n-seeds 10
    done
    python confidence_variants.py --dataset "$d" --n-seeds 10
done

python actionable_adult.py --n-seeds 10 --isolate-seeds

# Controlled studies with known topology
python synthetic_ring.py                                   # 2-D ring, two variants, 10 seeds
python synthetic_ring.py --mass 0.02 --tag m002            # DTM-mass sensitivity
python semisynthetic_gmc.py --isolate-seeds                # real GMC covariates: two_routes + ring
python face_controlled.py                                  # FACE on the same controlled setups

# GenRe baseline (PyTorch; slow on CPU). Settings used for the reported numbers:
python genre_baseline.py --dataset heloc --n-seeds 10 --epochs 200 --eval-every 10 \
       --layers 4 --lr 1e-3 --batch 256 --tag cpu
python genre_baseline.py --dataset gmc   --n-seeds 10 --epochs 30  --eval-every 5 \
       --layers 4 --lr 1e-3 --batch 256 --tag cpu
