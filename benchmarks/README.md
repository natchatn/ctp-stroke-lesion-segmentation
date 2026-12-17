# Benchmark artifacts

`validation.csv` contains the eight rows in the project report. Values come from the epoch with the highest recorded mean patient validation IoU for each run. The matched Dice uses that same epoch. The `shared_*` columns apply only to the paired CBV/CBF coverage comparison in the two CTP runs.

`heldout.json` records full and common-coverage metrics from the three validation-selected checkpoints, including the SHA-256 of each original weight file. The counts and overlap metrics are aggregated across the 22 internal held-out cases. `training-protocol.json` captures optimizer update and slice counts at each selected validation epoch plus the device recorded at run setup.
