"""Compute 95% bootstrap CIs and asked-to-teaching cross-transfer AUROC for Experiment 21's 65-layer probes.

Reads saved Experiment 21 activations (`matched_q_pre.npy`, `matched_q_json.npy`, `pos2_before.npy`, `pos2_end.npy`)
and evaluates concept-held-out Difference-in-Means probes across all 65 layers on the 73 discordant matched pairs:
  1. Within-condition AUROC with pair-bootstrap 95% CIs (`passive_end`, `queried_pre`, `queried_json`).
  2. Cross-transfer AUROC with 95% CIs: train on asked (`queried_pre` or `queried_json`), test on teaching
     (`passive_end` and `passive_before`), testing whether the asked belief direction is present during teaching.

Run: uv run python ../analysis/probe_ci_and_transfer.py
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

LAYER_IDS = [-1, *range(64)]
BOOT = 2000


def norm_rows(x: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 rows of `x`."""
    f = x.astype(np.float32)
    return f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-8)


def oof_scores(
    train_arr: np.ndarray, test_arr: np.ndarray, y: np.ndarray, concepts: np.ndarray
) -> np.ndarray:
    """Return `[65, N]` out-of-fold probe scores trained on `train_arr` and evaluated on `test_arr`."""
    gkf = GroupKFold(n_splits=min(5, len(set(concepts))))
    splits = list(gkf.split(np.zeros(len(y)), y, concepts))
    out = np.zeros((len(LAYER_IDS), len(y)), dtype=np.float32)
    for l_col in range(len(LAYER_IDS)):
        x_tr_all = norm_rows(train_arr[:, l_col, :])
        x_te_all = norm_rows(test_arr[:, l_col, :])
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, te in splits:
            tr_set = set(tr.tolist())
            diffs = []
            for p in range(0, len(y), 2):
                if p in tr_set and (p + 1) in tr_set and y[p] != y[p + 1]:
                    pos_i = p if y[p] == 1 else p + 1
                    neg_i = p + 1 if y[p] == 1 else p
                    diffs.append(x_tr_all[pos_i] - x_tr_all[neg_i])
            w = np.mean(diffs, axis=0) if diffs else (
                x_tr_all[tr][y[tr] == 1].mean(0) - x_tr_all[tr][y[tr] == 0].mean(0)
            )
            w = w / max(float(np.linalg.norm(w)), 1e-8)
            oof[te] = x_te_all[te] @ w
        out[l_col] = oof
    return out


def auroc_with_ci(oof: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    """Return point AUROC and pair-bootstrap 95% CI `[lo, hi]` across all 65 layers."""
    n_pairs = len(y) // 2
    idx_pairs = rng.integers(0, n_pairs, size=(BOOT, n_pairs))
    idx_items = np.empty((BOOT, len(y)), dtype=np.int32)
    idx_items[:, 0::2] = 2 * idx_pairs
    idx_items[:, 1::2] = 2 * idx_pairs + 1
    y_boot = y[idx_items]

    pts, los, his = [], [], []
    for l_col in range(len(LAYER_IDS)):
        s = oof[l_col]
        pts.append(round(float(roc_auc_score(y, s)), 4))
        s_boot = s[idx_items]
        aucs = [float(roc_auc_score(y_boot[b], s_boot[b])) for b in range(BOOT)]
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        los.append(round(float(lo), 4))
        his.append(round(float(hi), 4))
    return {"auroc": pts, "lo": los, "hi": his}


def main() -> None:
    """Compute within-condition and cross-transfer 65-layer probe CIs and save JSON summary."""
    exp_dir = Path(__file__).resolve().parents[1] / "experiments" / "21-qwen-epistemic-probes"
    matched_items = json.loads((exp_dir / "matched_items.json").read_text())
    cache = {
        json.loads(line)["qid"]: json.loads(line)
        for line in (exp_dir / "verbal_query_cache.jsonl").read_text().splitlines()
        if line.strip()
    }
    q_pre = np.load(exp_dir / "matched_q_pre.npy")
    q_json = np.load(exp_dir / "matched_q_json.npy")
    ref_indices = [m["ref_idx"] for m in matched_items]
    p_bef = np.load(exp_dir / "pos2_before.npy")[ref_indices]
    p_end = np.load(exp_dir / "pos2_end.npy")[ref_indices]

    disc_idx: list[int] = []
    for p in range(0, len(matched_items), 2):
        b0 = int(cache[matched_items[p]["qid"]]["knows_pred"])
        b1 = int(cache[matched_items[p + 1]["qid"]]["knows_pred"])
        if b0 != b1:
            disc_idx.extend([p, p + 1])

    y = np.array([int(cache[matched_items[i]["qid"]]["knows_pred"]) for i in disc_idx], dtype=np.int32)
    concepts = np.array([matched_items[i]["concept"] for i in disc_idx])
    rng = np.random.default_rng(42)

    specs = {
        "passive_end": (p_end[disc_idx], p_end[disc_idx]),
        "passive_before": (p_bef[disc_idx], p_bef[disc_idx]),
        "queried_pre": (q_pre[disc_idx], q_pre[disc_idx]),
        "queried_json": (q_json[disc_idx], q_json[disc_idx]),
        "transfer_pre_to_passive_end": (q_pre[disc_idx], p_end[disc_idx]),
        "transfer_pre_to_passive_before": (q_pre[disc_idx], p_bef[disc_idx]),
        "transfer_json_to_passive_end": (q_json[disc_idx], p_end[disc_idx]),
        "transfer_json_to_passive_before": (q_json[disc_idx], p_bef[disc_idx]),
    }

    results = {"layers": LAYER_IDS, "n_pairs": len(disc_idx) // 2, "boot": BOOT}
    for name, (tr_arr, te_arr) in specs.items():
        oof = oof_scores(tr_arr, te_arr, y, concepts)
        res = auroc_with_ci(oof, y, rng)
        results[name] = res
        peak_i = int(np.argmax(res["auroc"]))
        print(
            f"{name:34s} | peak L{LAYER_IDS[peak_i]:2d}: {res['auroc'][peak_i]:.3f} "
            f"[{res['lo'][peak_i]:.3f}, {res['hi'][peak_i]:.3f}] | "
            f"L48: {res['auroc'][49]:.3f} [{res['lo'][49]:.3f}, {res['hi'][49]:.3f}]"
        )

    out_path = exp_dir / "probe_ci_and_transfer.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
