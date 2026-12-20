"""Supporting table: how much does a syndrome reveal about the defect?

Figure 7 asks whether a decoder can adapt to a defect it is not told about. That is only
possible if the detection events of a shot carry information about the defect. This script
measures how much, with a separate classifier that sees exactly what a decoder sees (the
detection events) and is trained to answer:

* **Is there a defect in this shot?** Scored by the AUC: the probability that a random defect
  shot gets a higher "defect" score than a random clean shot. 0.5 = no information, 1 = perfect.
* **Which qubit is it?** Scored by top-1 accuracy over defect shots (chance = 1 / number of qubits),
  overall and on the defect shots the classifier is most confident about.

The classifier is the same MLP architecture as the decoders, with one output per class
("no defect", then one per qubit), trained with cross-entropy on fresh mixture shots at
p = 0.5%. If even a dedicated classifier can barely localize the defect, a decoder has little
to adapt to, and most of the oracle's gain in Figure 7 comes from being *told*. The probe is a
lower bound: a bigger model, or one trained longer, might find more in the same syndrome.

Run:     python experiments/defect_detectability.py
Writes:  results/defect_detectability.csv
"""

import csv
import time

import numpy as np
import torch
from torch import nn

from settings import DEFECT_PROB, DEFECT_STRENGTH, RESULTS

from neural_qec.defects import NO_DEFECT, DefectMixture
from neural_qec.models import MLPDecoder

P = 0.005
STEPS = {3: 4000, 5: 8000}
BATCH = 2048
TEST_SHOTS = 400_000
OUT = RESULTS / "defect_detectability.csv"


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (Mann-Whitney) formula. Ties get average ranks."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels.astype(bool)
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    torch.set_num_threads(2)
    rows = []
    for d in (3, 5):
        mix = DefectMixture(d, P, DEFECT_PROB, DEFECT_STRENGTH)
        keys = list(mix.circuits)  # NO_DEFECT first, then qubits
        to_class = {k: i for i, k in enumerate(keys)}
        n_qubits = len(keys) - 1
        model = MLPDecoder(mix.num_detectors, num_observables=len(keys), hidden=256, depth=3)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS[d])
        loss_fn = nn.CrossEntropyLoss()
        train = mix.compile_detector_sampler(seed=6_000_000 + d)
        start = time.perf_counter()
        for step in range(STEPS[d]):
            det, _ = train.sample(BATCH)
            y = torch.from_numpy(np.vectorize(to_class.get)(train.last_keys))
            model.train()
            loss = loss_fn(model(model.prepare(det)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        test = mix.compile_detector_sampler(seed=6_100_000 + d)
        det, _ = test.sample(TEST_SHOTS)
        true_keys = test.last_keys
        model.eval()
        with torch.inference_mode():
            probs = torch.softmax(model(model.prepare(det)), dim=1).numpy()
        p_defect = 1 - probs[:, 0]
        has_defect = true_keys != NO_DEFECT
        detect_auc = auc(p_defect, has_defect)
        # Localization: among defect shots, is the most likely qubit the right one?
        guess = np.array(keys)[1:][probs[:, 1:].argmax(axis=1)]
        correct = guess == true_keys
        conf = probs[:, 1:].max(axis=1)
        top = has_defect & (conf >= np.quantile(conf[has_defect], 0.9))
        row = dict(distance=d, p=P, qubits=n_qubits, train_shots=STEPS[d] * BATCH, test_shots=TEST_SHOTS,
                   detect_auc=detect_auc, locate_top1=float(correct[has_defect].mean()),
                   locate_top1_confident10=float(correct[top].mean()), chance_top1=1 / n_qubits,
                   minutes=(time.perf_counter() - start) / 60)
        rows.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
