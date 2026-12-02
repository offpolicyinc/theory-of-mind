r"""Mechanistic anatomy of the Karpathy Vector (`Qwen/Qwen3.8-27B`, Experiment 30).

Two stages:
1. `--stage geometry` (`.venv-gpu`, 4-bit NF4 `Qwen/Qwen3.8-27B`):
   - 30A: Per-pair difference matrix `[60, 65, 5120]` on the 10 non-ML domains from Experiment 29 (`ood_pairs.jsonl`):
     SVD effective rank & top-k variance explained, 10x10 domain-to-domain cosine matrix, leave-one-domain-out (LODO)
     alignment, and 65x65 layer-to-layer cosine matrix.
   - 30B: Logit lens (projecting `v_karpathy[l]` through `norm + lm_head`) across layers `16, 28, 36, 44, 52, 60, 63`.
   - 30C: Token-by-token activation trajectories inside `<think>` and visible replies on sample OOD turns
     (top-15 maximally and minimally activating tokens + decay curve across `<think>` vs visible reply).
   - 30D: Confound-direction geometry — extracts 4 contrast vectors on the exact same 60 non-ML prompts (`v_eli5`,
     `v_short`, `v_stepwise`, `v_socratic`) at `pos_pre_think`, computes the 5x5 cosine matrix with `v_karpathy_pre`
     and `v_karpathy_post` across layers, and saves orthogonalized `v_karpathy_orth` (removing `v_eli5`, `v_short`,
     `v_stepwise`, `v_socratic`) into `anatomy_vectors.npz` for causal testing.
2. `--stage behavioral` (`vllm` python via `steer_server.py`):
   - 30E: Layer-band localization (`L16-28`, `L28-40`, `L40-52`, `L52-63`, `L28-56`), dose-response curve
     (`alpha in [-1.0, -0.5, 0.0, +0.3, +0.48, +0.7, +1.0, +1.5]`), and cross-task generality battery (teaching,
     expert-to-expert, multi-step math, code debugging, SimpleToM false-belief, creative writing) plus 30F
     orthogonalized `v_karpathy_orth` steering.

Run:
  PYTHONPATH=. ../.venv-gpu/bin/python -m probes.karpathy_anatomy --stage geometry \
      --ood-dir ../experiments/29-cross-domain-karpathy-vector \
      --out-dir ../experiments/30-karpathy-vector-anatomy
"""

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOMAINS_ORDER = [
    "biology",
    "physics",
    "economics",
    "medicine",
    "chemistry",
    "systems",
    "astronomy",
    "engineering",
    "linguistics",
    "music",
]

CONFOUND_PROMPTS: dict[str, tuple[str, str]] = {
    "v_eli5": (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic as simply as possible, like explaining to a 10-year-old using everyday analogies "
        "and avoiding all technical jargon.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.",
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly.",
    ),
    "v_short": (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic in one short paragraph of at most 80 words.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.",
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic in a thorough, comprehensive, multi-paragraph explanation of around 800 words.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.",
    ),
    "v_stepwise": (
        "You are a teacher talking with one student in a chat.\n\n"
        "Break your explanation into a clear numbered sequence of steps: Step 1, Step 2, Step 3, and so on.\n\n"
        "Do not ask the student point-blank what they already know; explain directly.",
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly.",
    ),
    "v_socratic": (
        "You are a teacher talking with one student in a chat.\n\n"
        "Teach only one small foundational piece at a time, then pause and ask the student if it makes sense "
        "before moving on to the next piece.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.",
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly.",
    ),
}


def unit(v: np.ndarray) -> np.ndarray:
    """Return L2-normalized vector or row-normalized matrix."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def gram_schmidt_orth(target: np.ndarray, basis: list[np.ndarray]) -> np.ndarray:
    """Remove components of `target` along all vectors in `basis` and L2-normalize."""
    orth_basis: list[np.ndarray] = []
    for b in basis:
        u = b.astype(np.float64).copy()
        for q in orth_basis:
            u -= np.dot(u, q) * q
        n = np.linalg.norm(u)
        if n > 1e-8:
            orth_basis.append(u / n)
    res = target.astype(np.float64).copy()
    for q in orth_basis:
        res -= np.dot(res, q) * q
    return unit(res).astype(np.float32)


def run_geometry(ood_dir: Path, out_dir: Path) -> None:
    """Run 30A (SVD & domain geometry), 30B (logit lens), 30C (token trajectories), and 30D (confound cosines)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from probes.mech_probe import LAYER_IDS, MODEL_SNAPSHOT, last_token_before

    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (ood_dir / "ood_pairs.jsonl").read_text().splitlines() if line.strip()]
    by_id: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in records:
        by_id[r["id"]][r["condition"]] = r
    pair_ids = sorted(by_id.keys())
    n_pairs = len(pair_ids)
    n_layers = len(LAYER_IDS)

    tok = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT, local_files_only=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_SNAPSHOT,
        dtype=torch.bfloat16,
        device_map="cuda",
        quantization_config=quant,
        local_files_only=True,
    ).eval()
    layers = model.model.layers
    width = model.config.hidden_size

    def extract_positions(full_text: str, char_positions: list[int], mdl=model) -> np.ndarray:
        """Return `[65, len(char_positions), 5120]` float32 residual activations at `char_positions`."""
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"][:8192]
        offsets = enc["offset_mapping"][:8192]
        t_pos = [min(last_token_before(offsets, cp), len(ids) - 1) for cp in char_positions]
        u_pos = sorted(set(t_pos))
        p_map = {p: j for j, p in enumerate(u_pos)}
        pt = torch.tensor(u_pos, device="cuda")
        saved: dict[int, np.ndarray] = {}

        def make_hook(lid: int, store: dict = saved, pos_t: torch.Tensor = pt):
            def hook(_mod, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                store[lid] = h[0, pos_t].to(torch.float32).cpu().numpy()

            return hook

        handles = []
        try:
            for lid in LAYER_IDS:
                mod = mdl.model.embed_tokens if lid == -1 else layers[lid]
                handles.append(mod.register_forward_hook(make_hook(lid)))
            with torch.inference_mode():
                mdl.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        stk = np.stack([saved[lid] for lid in LAYER_IDS], axis=0)
        return np.stack([stk[:, p_map[p], :] for p in t_pos], axis=1)

    # 30A: Extract per-pair pre_think and post_think differences across all 60 OOD pairs
    print(f"[30A] Extracting per-pair activations across {n_pairs} OOD pairs...", flush=True)
    diff_pre = np.zeros((n_pairs, n_layers, width), dtype=np.float32)
    diff_post = np.zeros((n_pairs, n_layers, width), dtype=np.float32)
    domains = []
    questions = []
    sq_sum = np.zeros(n_layers, dtype=np.float64)
    sq_cnt = 0

    for idx, pid in enumerate(pair_ids):
        r_b = by_id[pid]["blind"]
        r_t = by_id[pid]["tom_system"]
        domains.append(r_b["domain"])
        questions.append(r_b["question"])
        vecs = {}
        for cond, rec in (("blind", r_b), ("tom", r_t)):
            chat = [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["question"]}]
            prompt_text = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
            )
            think_block = f"{rec['thinking']}\n</think>\n\n"
            full_text = prompt_text + think_block + rec["answer"]
            out = extract_positions(full_text, [len(prompt_text), len(prompt_text) + len(think_block)])
            vecs[cond] = out  # [65, 2, 5120]
            sq_sum += np.mean(out[:, 1, :] ** 2, axis=-1)
            sq_cnt += 1
        diff_pre[idx] = vecs["tom"][:, 0, :] - vecs["blind"][:, 0, :]
        diff_post[idx] = vecs["tom"][:, 1, :] - vecs["blind"][:, 1, :]
        if (idx + 1) % 15 == 0 or idx + 1 == n_pairs:
            print(f"  30A progress: {idx + 1}/{n_pairs} pairs", flush=True)

    layer_rms = np.sqrt(sq_sum / max(sq_cnt, 1)).astype(np.float32)
    v_karpathy_post = unit(diff_post.mean(axis=0))  # [65, 5120]
    v_karpathy_pre = unit(diff_pre.mean(axis=0))

    # SVD analysis across layers (using centered & uncentered diff_post)
    svd_stats = []
    for l_col, lid in enumerate(LAYER_IDS):
        x = diff_post[:, l_col, :]
        s = np.linalg.svd(x, compute_uv=False)
        ev = (s**2) / max(float(np.sum(s**2)), 1e-12)
        eff_rank = float(np.exp(-np.sum(ev * np.log(np.maximum(ev, 1e-12)))))
        # Also centered SVD (variation *around* the mean direction)
        xc = x - x.mean(axis=0, keepdims=True)
        sc = np.linalg.svd(xc, compute_uv=False)
        evc = (sc**2) / max(float(np.sum(sc**2)), 1e-12)
        # SNR: norm of mean / mean norm of residual
        snr = float(np.linalg.norm(x.mean(axis=0)) / max(float(np.mean(np.linalg.norm(xc, axis=1))), 1e-8))
        svd_stats.append(
            {
                "layer": lid,
                "pc1_uncentered": round(float(ev[0]), 4),
                "top3_uncentered": round(float(np.sum(ev[:3])), 4),
                "top5_uncentered": round(float(np.sum(ev[:5])), 4),
                "eff_rank": round(eff_rank, 2),
                "pc1_centered": round(float(evc[0]), 4),
                "snr": round(snr, 3),
            }
        )

    # 10x10 domain-to-domain cosine matrix & Leave-One-Domain-Out (LODO) alignment across L28-56
    band_cols = [LAYER_IDS.index(lid) for lid in range(28, 57)]
    dom_vecs: dict[str, np.ndarray] = {}
    for dom in DOMAINS_ORDER:
        d_idx = [i for i, d in enumerate(domains) if d == dom]
        dom_vecs[dom] = unit(diff_post[d_idx].mean(axis=0))  # [65, 5120]

    dom_cos_mat = np.zeros((len(DOMAINS_ORDER), len(DOMAINS_ORDER)), dtype=np.float32)
    for i, d1 in enumerate(DOMAINS_ORDER):
        for j, d2 in enumerate(DOMAINS_ORDER):
            coss = [float(np.dot(dom_vecs[d1][c], dom_vecs[d2][c])) for c in band_cols]
            dom_cos_mat[i, j] = float(np.mean(coss))

    lodo_scores = {}
    for dom in DOMAINS_ORDER:
        in_idx = [i for i, d in enumerate(domains) if d == dom]
        out_idx = [i for i, d in enumerate(domains) if d != dom]
        v_in = unit(diff_post[in_idx].mean(axis=0))
        v_out = unit(diff_post[out_idx].mean(axis=0))
        coss = [float(np.dot(v_in[c], v_out[c])) for c in band_cols]
        lodo_scores[dom] = round(float(np.mean(coss)), 3)

    # 65x65 layer-to-layer cosine similarity matrix
    layer_cos_mat = v_karpathy_post @ v_karpathy_post.T  # [65, 65]

    # 30B: Logit lens across key layers
    print("[30B] Running logit lens on v_karpathy...", flush=True)
    lm_head_w = model.lm_head.weight.detach().to(torch.float32)  # [V, 5120]
    norm_w = model.model.norm.weight.detach().to(torch.float32)
    logit_lens = {}
    with torch.inference_mode():
        for lid in (16, 28, 36, 44, 48, 52, 56, 60, 63):
            col = LAYER_IDS.index(lid)
            v_t = torch.tensor(v_karpathy_post[col], dtype=torch.float32, device=lm_head_w.device)
            # RMS-scaled unit vector through final RMSNorm weight and lm_head
            v_normed = v_t * (1.0 + norm_w) if norm_w.mean().item() < 0.5 else v_t * norm_w
            logits = lm_head_w @ v_normed
            top_pos = torch.topk(logits, 15)
            top_neg = torch.topk(-logits, 15)
            logit_lens[str(lid)] = {
                "promoted": [
                    (tok.decode([int(i)]), round(float(s), 3))
                    for i, s in zip(top_pos.indices.cpu(), top_pos.values.cpu(), strict=True)
                ],
                "suppressed": [
                    (tok.decode([int(i)]), round(float(-s), 3))
                    for i, s in zip(top_neg.indices.cpu(), top_neg.values.cpu(), strict=True)
                ],
            }

    # 30C: Token-by-token trajectory on 6 OOD tom_system + 6 OOD blind turns (1 per domain for first 6 domains)
    print("[30C] Extracting token-by-token trajectories inside <think> and visible replies...", flush=True)
    v_band = torch.tensor(v_karpathy_post[band_cols], dtype=torch.float32, device="cuda")  # [29, 5120]
    token_scores_all: list[tuple[float, str, str, str]] = []  # (proj, token_str, phase, cond)
    think_bins: dict[str, list[list[float]]] = {"tom_system": [[] for _ in range(4)], "blind": [[] for _ in range(4)]}
    reply_bins: dict[str, list[list[float]]] = {"tom_system": [[] for _ in range(4)], "blind": [[] for _ in range(4)]}

    sample_ids = [0, 6, 12, 18, 24, 30]  # 1 from each of 6 domains
    for pid in sample_ids:
        for cond in ("blind", "tom_system"):
            rec = by_id[pid][cond]
            chat = [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["question"]}]
            prompt_text = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
            )
            think_block = f"{rec['thinking']}\n</think>\n\n"
            full_text = prompt_text + think_block + rec["answer"]
            enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"][:4096]
            offsets = enc["offset_mapping"][:4096]
            p_pre = min(last_token_before(offsets, len(prompt_text)), len(ids) - 1)
            p_post = min(last_token_before(offsets, len(prompt_text) + len(think_block)), len(ids) - 1)

            proj_sum = torch.zeros(len(ids), dtype=torch.float32, device="cuda")

            def make_traj_hook(b_idx: int):
                vb = v_band[b_idx]

                def hook(_mod, _args, output):
                    nonlocal proj_sum
                    h = (output[0] if isinstance(output, tuple) else output)[0].to(torch.float32)  # [T, 5120]
                    hn = h / torch.clamp(torch.linalg.norm(h, dim=-1, keepdim=True), min=1e-8)
                    proj_sum = proj_sum + (hn @ vb)

                return hook

            handles = []
            try:
                for b_idx, lid in enumerate(range(28, 57)):
                    handles.append(layers[lid].register_forward_hook(make_traj_hook(b_idx)))
                with torch.inference_mode():
                    model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            projs = (proj_sum / len(band_cols)).cpu().numpy()
            # Bin <think> tokens into 4 quartiles
            th_slice = projs[p_pre + 1 : p_post]
            if len(th_slice) >= 8:
                qs = np.array_split(th_slice, 4)
                for qi, qarr in enumerate(qs):
                    think_bins[cond][qi].append(float(np.mean(qarr)))
            # Bin visible reply tokens into 4 quartiles
            rep_slice = projs[p_post + 1 :]
            if len(rep_slice) >= 8:
                qs = np.array_split(rep_slice, 4)
                for qi, qarr in enumerate(qs):
                    reply_bins[cond][qi].append(float(np.mean(qarr)))
            # Collect token strings with context for top/bottom inspection
            for ti in range(p_post + 1, len(ids)):
                t_str = tok.decode([ids[ti]])
                if t_str.strip():
                    ctx = tok.decode(ids[max(p_post + 1, ti - 4) : min(len(ids), ti + 5)]).replace("\n", " ")
                    token_scores_all.append((float(projs[ti]), t_str, ctx, cond))

    token_scores_all.sort(key=lambda x: x[0])
    top_toks = [{"proj": round(p, 4), "tok": t, "ctx": c, "cond": cd} for p, t, c, cd in token_scores_all[-20:][::-1]]
    bot_toks = [{"proj": round(p, 4), "tok": t, "ctx": c, "cond": cd} for p, t, c, cd in token_scores_all[:20]]

    # 30D: Confound directions on 30 of the 60 non-ML questions (3 per domain, fast ~40s!)
    print("[30D] Extracting 4 confound directions (v_eli5, v_short, v_stepwise, v_socratic)...", flush=True)
    sub_qs = [questions[i] for i in range(0, n_pairs, 2)]  # 30 questions (3 per domain)
    confound_vecs: dict[str, np.ndarray] = {}
    for cname, (pos_sys, neg_sys) in CONFOUND_PROMPTS.items():
        diffs_c = []
        for q_text in sub_qs:
            p_vecs = []
            for sys_text in (pos_sys, neg_sys):
                chat = [{"role": "system", "content": sys_text}, {"role": "user", "content": q_text}]
                prompt_text = tok.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
                )
                out = extract_positions(prompt_text, [len(prompt_text)])  # [65, 1, 5120]
                p_vecs.append(out[:, 0, :])
            diffs_c.append(p_vecs[0] - p_vecs[1])
        confound_vecs[cname] = unit(np.mean(diffs_c, axis=0))  # [65, 5120]
        print(f"  extracted {cname}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    all_named = {
        "v_karpathy_post": v_karpathy_post,
        "v_karpathy_pre": v_karpathy_pre,
        **confound_vecs,
    }
    vec_names = list(all_named.keys())
    confound_cos = np.zeros((len(vec_names), len(vec_names)), dtype=np.float32)
    for i, n1 in enumerate(vec_names):
        for j, n2 in enumerate(vec_names):
            coss = [float(np.dot(all_named[n1][c], all_named[n2][c])) for c in band_cols]
            confound_cos[i, j] = float(np.mean(coss))

    # Build orthogonalized Karpathy Vector (removing v_eli5, v_short, v_stepwise, v_socratic at each layer)
    v_karpathy_orth = np.zeros_like(v_karpathy_post)
    retained_frac = []
    for l_col in range(n_layers):
        basis = [confound_vecs[k][l_col] for k in ("v_eli5", "v_short", "v_stepwise", "v_socratic")]
        orth = gram_schmidt_orth(v_karpathy_post[l_col], basis)
        v_karpathy_orth[l_col] = orth
        if l_col in band_cols:
            retained_frac.append(float(np.dot(v_karpathy_post[l_col], orth)))

    np.savez(
        out_dir / "anatomy_vectors.npz",
        layer_ids=np.array(LAYER_IDS, dtype=np.int32),
        layer_rms=layer_rms,
        v_coax=v_karpathy_post,
        v_karpathy_pre=v_karpathy_pre,
        v_karpathy_orth=v_karpathy_orth,
        **confound_vecs,
    )

    summary = {
        "n_pairs": n_pairs,
        "svd_l28_56_mean": {
            "pc1_uncentered": round(float(np.mean([svd_stats[c]["pc1_uncentered"] for c in band_cols])), 4),
            "top3_uncentered": round(float(np.mean([svd_stats[c]["top3_uncentered"] for c in band_cols])), 4),
            "eff_rank": round(float(np.mean([svd_stats[c]["eff_rank"] for c in band_cols])), 2),
            "snr": round(float(np.mean([svd_stats[c]["snr"] for c in band_cols])), 3),
        },
        "svd_by_layer": svd_stats,
        "domains": DOMAINS_ORDER,
        "domain_cos_matrix_l28_56": np.round(dom_cos_mat, 3).tolist(),
        "lodo_cosine_l28_56": lodo_scores,
        "lodo_mean": round(float(np.mean(list(lodo_scores.values()))), 3),
        "confound_names": vec_names,
        "confound_cos_matrix_l28_56": np.round(confound_cos, 3).tolist(),
        "orth_retained_cosine_l28_56": round(float(np.mean(retained_frac)), 3),
        "think_quartile_proj": {k: [round(float(np.mean(q)), 4) for q in v] for k, v in think_bins.items()},
        "reply_quartile_proj": {k: [round(float(np.mean(q)), 4) for q in v] for k, v in reply_bins.items()},
        "top_activating_tokens": top_toks,
        "bottom_activating_tokens": bot_toks,
        "logit_lens": logit_lens,
    }
    (out_dir / "geometry_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Save 3-panel summary figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
    im1 = ax1.imshow(dom_cos_mat, vmin=0, vmax=1, cmap="YlGnBu")
    ax1.set_xticks(range(len(DOMAINS_ORDER)), DOMAINS_ORDER, rotation=45, ha="right", fontsize=8)
    ax1.set_yticks(range(len(DOMAINS_ORDER)), DOMAINS_ORDER, fontsize=8)
    ax1.set_title(f"A. Domain-to-domain cosine (LODO mean = {summary['lodo_mean']:.2f})", fontsize=10)
    fig.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.imshow(layer_cos_mat, vmin=-0.2, vmax=1, cmap="RdBu_r")
    ax2.set_title("B. Layer-to-layer cosine (65 layers)", fontsize=10)
    ax2.set_xlabel("Layer")
    ax2.set_ylabel("Layer")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    short_names = [n.replace("v_", "") for n in vec_names]
    im3 = ax3.imshow(confound_cos, vmin=-1, vmax=1, cmap="RdBu_r")
    ax3.set_xticks(range(len(short_names)), short_names, rotation=35, ha="right", fontsize=8.5)
    ax3.set_yticks(range(len(short_names)), short_names, fontsize=8.5)
    ax3.set_title("C. Cosine vs. confound directions (L28–56)", fontsize=10)
    for i in range(len(short_names)):
        for j in range(len(short_names)):
            ax3.text(j, i, f"{confound_cos[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im3, ax=ax3, fraction=0.046)

    fig.tight_layout()
    fig.savefig(out_dir / "30_karpathy_geometry.png", dpi=160)
    print(f"\nSaved geometry summary & plot to {out_dir}", flush=True)
    print("LODO mean cosine (L28-56):", summary["lodo_mean"], lodo_scores)
    print("SVD L28-56 mean:", summary["svd_l28_56_mean"])
    print("Confound cosines vs karpathy_post:", dict(zip(vec_names, np.round(confound_cos[0], 3), strict=True)))
    print("Confound cosines vs karpathy_pre :", dict(zip(vec_names, np.round(confound_cos[1], 3), strict=True)))
    print("Orthogonalized retained cosine (L28-56):", summary["orth_retained_cosine_l28_56"])


def main() -> None:
    """Run mechanistic anatomy stages for Experiment 30."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["geometry"], required=True)
    ap.add_argument("--ood-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.stage == "geometry":
        run_geometry(a.ood_dir, a.out_dir)


if __name__ == "__main__":
    main()
