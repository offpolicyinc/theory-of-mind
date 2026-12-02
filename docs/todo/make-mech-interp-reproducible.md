# Commit the missing mech interp code and store the vectors and activations

## Why

- **Missing code.** No committed script makes the heading-corrected in-domain vector of Experiment 26. `matched_epistemic_probe.py` saves the uncorrected difference as `v_coax`. Experiment 26's README says that 0% and 3% of the replies behind the corrected vector start with a `#` heading, and does not name the runs that those replies come from.
- **Missing data.** `.gitignore` excludes `*.npy` and `*.npz`, so the steering vectors and activations are not in git. The scripts contain paths on one Linux GPU machine.

## What to do

1. Commit the script that makes the corrected vector, and name the runs that the script reads.
2. Commit the small `steering_vectors.npz` files, and store the large activation files in shared storage with a recorded path.
3. Replace the hard-coded machine paths with settings.

## Done when

Someone with a GPU and the repo can rebuild every mech interp figure.
