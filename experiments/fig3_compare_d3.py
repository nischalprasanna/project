"""Figure 3: neural decoders vs matching at distance 3.

Needs trained checkpoints:  python experiments/train_decoder.py --kind mlp --distance 3  (and cnn)
Run:     python experiments/fig3_compare_d3.py           (evaluate + plot)
         python experiments/fig3_compare_d3.py --plot     (re-plot from the CSV only)
Writes:  results/fig3_compare_d3.csv and .png
"""

import sys

from compare_common import plot_comparison, results_paths, run_comparison

DISTANCE = 3
CSV, PNG = results_paths("fig3_compare_d3")

if __name__ == "__main__":
    if "--plot" not in sys.argv:
        run_comparison(DISTANCE, CSV)
    plot_comparison(DISTANCE, CSV, PNG)
