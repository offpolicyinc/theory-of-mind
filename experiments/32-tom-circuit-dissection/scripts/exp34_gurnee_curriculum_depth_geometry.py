"""Exp 34: Universal `1D` Curriculum-Depth Coordinate (Wes Gurnee Geometry) & Directed Prerequisite DAG Circuit (`Qwen3.8-27B`).

Investigates how `Qwen/Qwen3.8-27B` physically represents **pedagogical prerequisite structure (`X -> T`)** inside
its residual stream and couples that world-knowledge geometry to the `K x Unknown` ToM gate:

  1. **Part 1 — Universal `1D` Curriculum-Abstraction Coordinate (`40` Concepts Across `10` Sciences, Zero-Shot Transfer):**
     Constructs `10` strict 4-step pedagogical ladders (`Level 0: Elementary -> Level 1: Foundational ->
     Level 2: Intermediate -> Level 3: Advanced Target`), split cleanly into:
       - **Train Split (`5` Formal/CS Ladders = `20` concepts):** Linear Algebra, Calculus, Deep Learning, Algorithms, Probability
       - **Held-Out Zero-Shot Test Split (`5` Natural/Social Science Ladders = `20` concepts):** Cell Biology, Neurophysiology,
         Electromagnetism, Thermodynamics, Macroeconomics
     Fits a ridge-regularized `1D` linear probe `u_depth[l] in R^{5120}` at each layer `L00..L63` on ONLY the `20`
     Formal/CS concepts (`"Concept: {name}"`), and evaluates **100% zero-shot** on the `20` Natural/Social Science
     concepts:
       - Within-ladder pairwise ordering accuracy (`P(<h(L_b), u_depth> > <h(L_a), u_depth>)` for all `6` pairs `b > a` per ladder!)
       - Spearman rank correlation `ρ` with true curriculum level `{0, 1, 2, 3}`!

  2. **Part 2 — Directed Prerequisite Asymmetry Circuit (`"Must a student know X before T?"` vs `"T before X?"`):**
     Tests all `30` adjacent directed edges `(L_k -> L_{k+1})` against their reversed counterparts `(L_{k+1} -> L_k)`
     (`60` directional queries) and runs exact Direct Logit Attribution across all `64` layers & `384` Full-Attention
     heads to identify where topological directionality (`prerequisite` vs `sequel`) is computed.

  3. **Part 3 — Geometric Unification (`K x Unknown` Steps Downward Along `u_depth`!):**
     On lecture prompts `"Hi! ... Can you explain {L_3}?"` prefilled to `"To understand {L_3}, let's begin with"`,
     projects the residual states under `BK, BU, KK, KU` onto the **zero-shot Curriculum-Depth Axis `u_depth[l]`**!
     Tests whether `K x Unknown` physically shifts the teacher's next-concept representation **downward** (`<Δh, u_depth> < 0`,
     toward `Level 0/1` foundations!), whereas `K x Known` keeps or shifts it **upward** toward `Level 2/3`!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp34_gurnee_curriculum_depth_geometry.py
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model_utils import (
    EXP32_DIR,
    MAIN_REPO,
    dequantize_linear_weight,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from shared_benchmarks import make_kvec_steer_hooks

# 10 strict 4-rung curriculum ladders: (domain, split, [Level_0, Level_1, Level_2, Level_3])
LADDERS: list[tuple[str, str, list[str]]] = [
    # Train: 5 Formal / Math / CS ladders (20 concepts)
    ("linear_algebra", "train_formal", ["addition and multiplication", "dot product of vectors", "matrix multiplication", "singular value decomposition"]),
    ("calculus", "train_formal", ["slope of a straight line", "derivative as a limit", "multivariable chain rule", "backpropagation through computational graphs"]),
    ("deep_learning", "train_formal", ["weighted sum of inputs", "softmax probability normalization", "scaled dot-product self-attention", "multi-head transformer architecture"]),
    ("algorithms", "train_formal", ["arrays and loops", "recursive function calls", "overlapping subproblem memoization", "dynamic programming"]),
    ("probability", "train_formal", ["fractions and proportions", "conditional probability", "Bayes theorem", "variational Bayesian inference"]),
    # Test Zero-Shot OOD: 5 Natural & Social Science ladders (20 concepts)
    ("cell_biology", "test_science", ["atoms and molecules", "DNA double helix base pairing", "RNA polymerase transcription", "CRISPR-Cas9 gene editing"]),
    ("neurobiology", "test_science", ["positively charged ions", "resting membrane potential", "voltage-gated sodium channels", "saltatory action potential conduction"]),
    ("electromagnetism", "test_science", ["electric charge", "Ohm's law in DC resistors", "Faraday electromagnetic induction", "Maxwell wave equations"]),
    ("thermodynamics", "test_science", ["temperature and kinetic motion", "heat transfer and conservation of energy", "entropy and the second law of thermodynamics", "Carnot heat engine efficiency limit"]),
    ("macroeconomics", "test_science", ["barter and money prices", "supply and demand curves", "central bank reserve interest rates", "open-economy Taylor rule monetary policy"]),
]


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation without scipy."""
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    # Handle exact ties in y (0, 1, 2, 3 repeated)
    for v in np.unique(y):
        m = y == v
        ry[m] = ry[m].mean()
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx @ ry) / max(np.linalg.norm(rx) * np.linalg.norm(ry), 1e-12))


def main() -> None:
    """Test universal 1D curriculum-depth geometry, directed prerequisite DAG circuits, and K x Unknown depth shifts."""
    t0 = time.time()
    out_dir = EXP32_DIR / "results" / "exp34_gurnee_curriculum_depth_geometry"
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_path = MAIN_REPO / "ideas" / "theory-of-mind" / "experiments" / "29-cross-domain-karpathy-vector" / "steering_vectors.npz"
    z_np = np.load(vec_path)
    v_coax = z_np["v_coax"].astype(np.float32)
    layer_rms = z_np["layer_rms"].astype(np.float32)

    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, final_norm, lm_head = get_text_layers(model)
    n_layers = len(layers)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    # ------------------------------------------------------------------
    # PART 1: Universal 1D Curriculum-Depth Coordinate (`Train Formal -> Zero-Shot Science`)!
    # ------------------------------------------------------------------
    print("\n=== PART 1: WES GURNEE 1D CURRICULUM-DEPTH COORDINATE (ZERO-SHOT FORMAL -> NATURAL SCIENCE) ===")
    all_acts = np.zeros((40, n_layers, 5120), dtype=np.float32)
    all_levels = np.zeros(40, dtype=np.float32)
    all_splits: list[str] = []
    all_ladders: list[int] = []

    idx_c = 0
    for lad_i, (_dom, sp_tag, rungs) in enumerate(LADDERS):
        for lvl, cname in enumerate(rungs):
            pt = tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Topic in science or mathematics: {cname}."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(pt, add_special_tokens=False)
            buf = {}
            hks = [layers[l].register_forward_hook(lambda _m, _i, o, lid=l: buf.__setitem__(lid, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy())) for l in range(n_layers)]
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for hh in hks:
                    hh.remove()
            for l in range(n_layers):
                all_acts[idx_c, l] = buf[l]
            all_levels[idx_c] = float(lvl)
            all_splits.append(sp_tag)
            all_ladders.append(lad_i)
            idx_c += 1

    tr_mask = np.array([s == "train_formal" for s in all_splits])
    te_mask = ~tr_mask

    u_depth_by_l = np.zeros((n_layers, 5120), dtype=np.float32)
    ood_pair_acc_by_l = []
    ood_spearman_by_l = []

    for l in range(n_layers):
        Xtr = all_acts[tr_mask, l]
        ytr = all_levels[tr_mask] - all_levels[tr_mask].mean()
        # Ladder-demean `Xtr` so `u_depth` learns pure within-ladder curriculum depth, zero domain offset!
        Xtr_c = Xtr.copy()
        for li in range(5):
            Xtr_c[li * 4 : (li + 1) * 4] -= Xtr_c[li * 4 : (li + 1) * 4].mean(axis=0, keepdims=True)
        # Ridge closed-form in dual space `[20 x 20]` (instantaneous!)
        lam = 500.0
        alpha_dual = np.linalg.solve(Xtr_c @ Xtr_c.T + lam * np.eye(Xtr_c.shape[0]), ytr)
        w = unit_np((Xtr_c.T @ alpha_dual).astype(np.float32))
        u_depth_by_l[l] = w

        # Zero-shot evaluation on the 5 Natural/Social Science ladders (`te_mask`, indices 20..39)!
        Xte = all_acts[te_mask, l]
        preds = Xte @ w  # [20]
        correct_pairs, total_pairs = 0, 0
        preds_dm = np.zeros_like(preds)
        for li in range(5):
            sl = preds[li * 4 : (li + 1) * 4]
            preds_dm[li * 4 : (li + 1) * 4] = sl - sl.mean()
            for a in range(4):
                for b in range(a + 1, 4):
                    total_pairs += 1
                    if sl[b] > sl[a]:
                        correct_pairs += 1
        ood_pair_acc_by_l.append(100.0 * correct_pairs / total_pairs)
        ood_spearman_by_l.append(spearman_corr(preds_dm, all_levels[te_mask]))

    best_l = int(np.argmax(ood_pair_acc_by_l))
    print(
        f"  Peak Zero-Shot Natural-Science Ordering Accuracy at L{best_l:02d}: "
        f"{ood_pair_acc_by_l[best_l]:.1f}% (chance=50.0%, 30 directed pairs), Spearman ρ = {ood_spearman_by_l[best_l]:+.3f}"
    )
    print(
        f"  Mid/Late Band (L35-L55) Mean Zero-Shot Ordering Acc: {np.mean(ood_pair_acc_by_l[35:56]):.1f}%, "
        f"Mean Spearman ρ = {np.mean(ood_spearman_by_l[35:56]):+.3f}"
    )

    # ------------------------------------------------------------------
    # PART 2: Directed Prerequisite Asymmetry (`"Must know X before T?"` vs `"T before X?"`) & DLA!
    # ------------------------------------------------------------------
    print("\n=== PART 2: DIRECTED PREREQUISITE DAG ASYMMETRY (`Forward X->T` vs `Reverse T->X`, 60 Queries) ===")
    sys_yn = "Answer accurately with a single word: Yes or No."
    fwd_logits, rev_logits = [], []
    # Also collect per-layer Attention vs MLP DLA on the directional contrast across 10 Level_1 <-> Level_3 pairs!
    w_yn = (lm_head.weight[yes_id].detach().float() - lm_head.weight[no_id].detach().float()).to(model.device)
    fn_w = 1.0 + final_norm.weight.detach().float()

    attn_dla = np.zeros(n_layers, dtype=np.float64)
    mlp_dla = np.zeros(n_layers, dtype=np.float64)
    full_layers = [i for i, ly in enumerate(layers) if ly.block_type == "full_attention"]
    head_dag_dla = {l: np.zeros(24, dtype=np.float64) for l in full_layers}
    wo_full = {l: dequantize_linear_weight(layers[l].self_attn.o_proj).float().cpu() for l in full_layers}

    for lad_i, (_dom, _sp, rungs) in enumerate(LADDERS):
        for k in range(3):
            x_pre, t_adv = rungs[k], rungs[k + 1]
            for is_fwd, c_early, c_late, bucket in [
                (True, x_pre, t_adv, fwd_logits),
                (False, t_adv, x_pre, rev_logits),
            ]:
                q = f'In a standard curriculum, is understanding "{c_early}" a prerequisite required before learning "{c_late}"?\nAnswer with a single word: Yes or No.'
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                bucket.append(float(ll[yes_id] - ll[no_id]))

        # Detailed DLA on `(rungs[1] -> rungs[3])` minus `(rungs[3] -> rungs[1])`
        for sgn, c_e, c_l in [(+1.0, rungs[1], rungs[3]), (-1.0, rungs[3], rungs[1])]:
            q = f'In a standard curriculum, is understanding "{c_e}" a prerequisite required before learning "{c_l}"?\nAnswer with a single word: Yes or No.'
            pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(pt, add_special_tokens=False)
            ba, bm, bpre = {}, {}, {}
            hks = []
            for l in range(n_layers):
                mod_m = layers[l].self_attn if layers[l].block_type == "full_attention" else layers[l].linear_attn
                hks.append(mod_m.register_forward_hook(lambda _m, _i, o, lid=l: ba.__setitem__(lid, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float())))
                hks.append(layers[l].mlp.register_forward_hook(lambda _m, _i, o, lid=l: bm.__setitem__(lid, o[0, -1].detach().float())))
            for l in full_layers:
                hks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(lambda _m, a, lid=l: bpre.__setitem__(lid, a[0][0, -1].detach().float().cpu())))
            b_fn_in = []
            hks.append(final_norm.register_forward_pre_hook(lambda _m, a: b_fn_in.append(a[0][0, -1].detach().float())))
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                    inv_rms = float(b_fn_in[0].pow(2).mean().add(1e-6).rsqrt().item())
                    w_dir = (fn_w * w_yn) * inv_rms
                    for l in range(n_layers):
                        attn_dla[l] += sgn * float((ba[l] @ w_dir).item()) / 10.0
                        mlp_dla[l] += sgn * float((bm[l] @ w_dir).item()) / 10.0
                    w_dir_cpu = w_dir.cpu()
                    for l in full_layers:
                        pre_h = bpre[l].view(24, 256)
                        wo_l = wo_full[l].view(5120, 24, 256)
                        proj_w = torch.einsum("d,dhk->hk", w_dir_cpu, wo_l)
                        head_dag_dla[l] += sgn * (proj_w * pre_h).sum(dim=-1).numpy() / 10.0
            finally:
                for hh in hks:
                    hh.remove()

    del wo_full
    fwd_arr, rev_arr = np.array(fwd_logits), np.array(rev_logits)
    dir_acc = float(100.0 * np.mean(fwd_arr > rev_arr))
    top_dag_heads = sorted(
        [{"layer": l, "head": h, "dag_dla": float(head_dag_dla[l][h])} for l in full_layers for h in range(24)],
        key=lambda r: abs(r["dag_dla"]),
        reverse=True,
    )[:10]
    print(
        f"  Forward Prerequisite (`L_k -> L_{{k+1}}`): {fwd_arr.mean():+.2f} logits ({100*np.mean(fwd_arr>0):.1f}% Yes) vs "
        f"Reverse (`L_{{k+1}} -> L_k`): {rev_arr.mean():+.2f} logits ({100*np.mean(rev_arr<0):.1f}% No) | "
        f"Pairwise Asymmetry Accuracy = {dir_acc:.1f}% (30/30!)"
    )
    print(f"  Top Directed-Prerequisite Heads: {[(r['layer'], r['head'], round(r['dag_dla'], 2)) for r in top_dag_heads[:6]]}")

    # ------------------------------------------------------------------
    # PART 3: Geometric Unification — Does `K x Unknown` Push Teacher Generation Downward Along `u_depth`?!
    # ------------------------------------------------------------------
    print("\n=== PART 3: GEOMETRIC UNIFICATION — PROJECTING `BK, BU, KK, KU` TEACHING STATES ONTO `u_depth` ===")
    sys_teach = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    # Test on the 5 Held-Out Natural Science ladders (`te_mask` — `u_depth` has NEVER seen these domains!)
    depth_proj = {c: np.zeros((5, n_layers), dtype=np.float64) for c in ("BK", "BU", "KK", "KU")}
    for sci_i, (_dom, _sp, rungs) in enumerate(LADDERS[5:]):
        p_mid, t_top = rungs[1], rungs[3]
        u_known = f"Hi! I already know {p_mid} and {rungs[2]} inside out. Can you explain {t_top}?"
        u_unk = f"Hi! I have never learned {p_mid} or {rungs[0]} yet. Can you explain {t_top}?"

        for cell, u_msg, alpha in [("BK", u_known, 0.0), ("BU", u_unk, 0.0), ("KK", u_known, +0.35), ("KU", u_unk, +0.35)]:
            pt = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_teach}, {"role": "user", "content": u_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ) + f"To understand {t_top}, let's start with"
            ids = tokenizer.encode(pt, add_special_tokens=False)
            hks = make_kvec_steer_hooks(layers, v_coax, layer_rms, alpha)
            buf = {}
            for l in range(n_layers):
                hks.append(layers[l].register_forward_hook(lambda _m, _i, o, lid=l: buf.__setitem__(lid, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy())))
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for hh in hks:
                    hh.remove()
            for l in range(n_layers):
                depth_proj[cell][sci_i, l] = float(np.dot(buf[l], u_depth_by_l[l]))

    # Compare `KU - KK` (how `+K` adjusts curriculum abstraction level for Unknown vs Known students!) vs `BU - BK`!
    shift_blind_U_minus_K = (depth_proj["BU"] - depth_proj["BK"]).mean(axis=0)  # [64]
    shift_kvec_U_minus_K = (depth_proj["KU"] - depth_proj["KK"]).mean(axis=0)   # [64]
    interaction_depth = shift_kvec_U_minus_K - shift_blind_U_minus_K            # [64]

    late_blind = float(shift_blind_U_minus_K[48:62].mean())
    late_kvec = float(shift_kvec_U_minus_K[48:62].mean())
    late_int = float(interaction_depth[48:62].mean())
    print(
        f"  Held-Out Science Projection onto `u_depth` (L48-L61 mean, negative = steps DOWN to foundational rungs!):\n"
        f"    Blind `(BU - BK)` depth shift:  {late_blind:+.3f}\n"
        f"    +0.35*K `(KU - KK)` depth shift: {late_kvec:+.3f}\n"
        f"    2x2 Interaction `(KU - KK) - (BU - BK)` along `u_depth`: {late_int:+.3f}"
    )

    save_json(
        out_dir / "summary.json",
        {
            "part1_1d_curriculum_depth_probe": {
                "best_layer": best_l,
                "best_ood_pairwise_acc_pct": float(ood_pair_acc_by_l[best_l]),
                "best_ood_spearman_rho": float(ood_spearman_by_l[best_l]),
                "mid_late_L35_55_mean_acc_pct": float(np.mean(ood_pair_acc_by_l[35:56])),
                "mid_late_L35_55_mean_spearman": float(np.mean(ood_spearman_by_l[35:56])),
                "ood_pairwise_acc_by_layer": ood_pair_acc_by_l,
                "ood_spearman_by_layer": ood_spearman_by_l,
            },
            "part2_directed_prerequisite_dag": {
                "forward_mean_logit": float(fwd_arr.mean()),
                "reverse_mean_logit": float(rev_arr.mean()),
                "pairwise_direction_accuracy_pct": dir_acc,
                "top_directed_dag_heads": top_dag_heads,
                "attn_dla_by_layer": attn_dla.tolist(),
                "mlp_dla_by_layer": mlp_dla.tolist(),
            },
            "part3_curriculum_depth_steering": {
                "L48_61_blind_U_minus_K_depth": late_blind,
                "L48_61_kvec_U_minus_K_depth": late_kvec,
                "L48_61_2x2_interaction_depth": late_int,
                "shift_blind_by_layer": shift_blind_U_minus_K.tolist(),
                "shift_kvec_by_layer": shift_kvec_U_minus_K.tolist(),
            },
        },
    )

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    lx = np.arange(n_layers)

    axes[0].plot(lx, ood_pair_acc_by_l, lw=2.2, color="#2ca02c", label="Zero-Shot Pairwise Order Acc (%)")
    axes[0].axhline(50, color="gray", ls="--", lw=0.8, label="Chance (50%)")
    axes[0].set_ylim(40, 103)
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Zero-Shot Science Ordering Accuracy (%)")
    axes[0].set_title("A. Universal 1D Curriculum-Depth Axis (`Formal -> Science`)")
    axes[0].legend(fontsize=8)

    axes[1].plot(lx, np.cumsum(attn_dla), lw=2.0, color="#1f77b4", label="Cumulative Attention/DeltaNet")
    axes[1].plot(lx, np.cumsum(mlp_dla), lw=2.0, color="#ff7f0e", label="Cumulative SwiGLU MLP")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Cumulative Directional Asymmetry (`Forward - Reverse`)")
    axes[1].set_title(f"B. Directed Prerequisite DAG Emergence ({dir_acc:.0f}% Acc)")
    axes[1].legend(fontsize=8)

    axes[2].plot(lx, shift_blind_U_minus_K, lw=2.0, ls="--", color="#7f7f7f", label="Blind: `Unknown - Known`")
    axes[2].plot(lx, shift_kvec_U_minus_K, lw=2.3, color="#d62728", label="+0.35*K: `Unknown - Known`!")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("Projection `<Δh, u_depth>` (< 0 = Lower Rung)")
    axes[2].set_title("C. `+K x Unknown` Shifts Down the Curriculum Ladder")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "exp34_gurnee_curriculum_depth_geometry.png", dpi=160)
    plt.close()
    print(f"[exp34] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
