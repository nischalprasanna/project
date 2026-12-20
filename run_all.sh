#!/usr/bin/env bash
# Reproduce every result in results/ from scratch (about 4.5 hours on a 4-core CPU).
# Each step can also be run on its own. See README.md, "Reproduce".
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest                                            # < 1 min

cd experiments
python fig1_matching_threshold.py                           # ~5 min
python train_decoder.py --kind mlp --distance 3             # ~4 min
python train_decoder.py --kind cnn --distance 3             # ~5 min
python train_decoder.py --kind mlp --distance 5             # ~20 min
python train_decoder.py --kind cnn --distance 5             # ~65 min (60k steps)
python fig2_training_curves.py                              # ~1 min
python fig3_compare_d3.py                                   # evaluation on held-out shots
python fig4_compare_d5.py
python paired_vs_correlated.py                              # same shots, correlated MWPM as reference
python fig5_decode_time.py                                  # run on an idle machine
python device_noise_sweep.py                                # ~6 min, matching only, several devices
python train_device_decoder.py --kind mlp --distance 3      # ~1 min, fine-tune on the device
python train_device_decoder.py --kind cnn --distance 5      # ~30 min
python fig6_miscalibrated.py --distance 3                   # ~3 min
python fig6_miscalibrated.py --distance 5                   # ~15 min
python train_device_decoder.py --kind mlp --distance 3 --noise defect   # ~2 min
python train_device_decoder.py --kind cnn --distance 5 --noise defect   # ~35 min
python fig7_defects.py --distance 3                         # ~4 min
python fig7_defects.py --distance 5                         # ~20 min
python defect_detectability.py                              # ~4 min, does one syndrome reveal the defect?
python demo_error_chains.py                                 # learning demo, prints a table
python summarize_results.py                                 # headline numbers for the README
