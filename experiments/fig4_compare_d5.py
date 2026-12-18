"""Figure 4: neural decoders vs matching at distance 5.

Needs trained checkpoints:  python experiments/train_decoder.py --kind mlp --distance 5  (and cnn)
Run:     python experiments/fig4_compare_d5.py           (evaluate + plot)
         python experiments/fig4_compare_d5.py --plot     (re-plot from the CSV only)
Writes:  results/fig4_compare_d5.csv and .png
"""

import sys

from compare_common import plot_comparison, results_paths, run_comparison

DISTANCE = 5
CSV, PNG = results_paths("fig4_compare_d5")

if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run_comparison(DISTANCE, CSV)
    plot_comparison(DISTANCE, CSV, PNG)
