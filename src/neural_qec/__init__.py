"""Neural-network vs matching decoders for the rotated surface code.

Module map (read in this order, matching LEARNING.md):

* ``circuits``: build the noisy Stim memory experiment
* ``sampling``: draw shots (detection events + true observable flips)
* ``layout``: place detectors on a (time, row, col) grid for the CNN
* ``matching``: PyMatching baseline (MWPM and correlated MWPM)
* ``models``: MLP and CNN architectures
* ``train``: supervised training on fresh Stim samples
* ``neural_decoder``: wrap a trained model as a decoder, save and load checkpoints
* ``evaluate``: logical error rates and decode times on shared shots
* ``stats``: Wilson intervals, per-round conversion, paired McNemar test
* ``plotting``: shared plot helpers for the experiments/ scripts
"""
