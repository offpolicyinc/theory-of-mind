# Bring the mech interp names and docs up to date

## Why

- **One direction has three names.** The direction is `v_coax` on disk, the Tutor Vector (`v_tutor`) in most docs, and the Karpathy Vector on the site and in Experiment 29.
- **The docs stop early.** The project README and `paper-outline.md` do not include Experiment 29.
- **Experiment numbers repeat.** The numbers 23, 25 and 26 are each used by two experiment folders.
- **"Uncapped" replies have a cap.** `--no-word-limit` removes the 300-word instruction, but `MAX_TEXT_TOKENS` in `run/qwen_llm.py` still ends each reply at 2,200 tokens. Some replies are cut off without steering too.

## What to do

1. Choose one name for the direction and use that name in the docs, the code and the site.
2. Add Experiment 29 to the project README and `paper-outline.md` once `rerun-out-of-domain-steering.md` is finished.
3. Give each experiment folder its own number, and update the links and commands that use the old numbers.
4. State the 2,200-token limit wherever the docs and the site say "uncapped", and report how many replies reach the limit in each condition.

## Done when

The paper, the site and the repo use one name and one number for each thing.
