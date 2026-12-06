#!/usr/bin/env python3
"""Exp 93: Saxe-Kanwisher (`2003`) Domain-Specificity Dissociation (`Social Epistemic Mind` vs. `Social Affective Desire` vs. `Inanimate Machine / Container State` on `100%` Grammar-Matched Clauses).

Tests cognitive neuroscience's foundational Theory-of-Mind question (Rebecca Saxe & Nancy Kanwisher,
2003, *NeuroImage* — `rTPJ` mentalizing vs. non-social False Photograph / physical world state):
  - Does `Qwen3.8-27B`'s `.` `KV` Hash Table (`L27.KV2`), `Retr15` reader bank, `L47` convergence zone,
    and `Champion Joint L35–55` effector circuit implement a **purely domain-specific Mental-State code**,
    a **purely domain-general Presence/Absence property code**, or a **Factorized Multiplexed Code**
    (`shared relational +/- polarity on '.'` × `orthogonal Social-Mind & Epistemic-Specific axes`)?

Evaluates `16` concepts across `4` strictly syntax-matched clause structures:
  1. `1_Social_Epistemic_Mind`: `"Student Alice already understands {X}. Student Alice has never learned {Y}."`
  2. `2_Social_Affective_Desire`: `"Reader Alice genuinely enjoys {X}. Reader Alice strongly dislikes {Y}."`
  3. `3_Physical_Server_State`: `"Server Alpha already runs module {X}. Server Alpha has never installed module {Y}."`
  4. `4_Physical_Vault_Inventory`: `"Archive Alpha already stores file {X}. Archive Alpha has never contained file {Y}."`

Runs three measurements:
  - **Part 1 (`4 × 4` `L27.KV2` `.` Value & `L47` Residual Geometry + Orthogonal `u_SocialMind` & `u_Epistemic` `LOCO` AUROC)**
  - **Part 2 (`-Retr15` vs. `-L47.H17` Causal Lesion Across All `4` Domains)**
  - **Part 3 (`Champion Joint L35–55` Behavioral Specificity: Human Pedagogy vs. Inanimate Server CLI Commands)**
"""

from __future__ import annotations

import gc
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from exp25_training_gradient_routing import ITEMS, eval_ood_crossover
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import attach_27b_full_attn_lora

OUT_DIR = EXP32_DIR / "results" / "exp93_kanwisher_domain_specificity_social_vs_physical_state"
EXP90_CKPT = EXP32_DIR / "training" / "results" / "exp90_grand_final_10suite_champion_checkpoint" / "champion_joint_L35_55_r8.pt"

INANIMATE_SERVER_CLI_8 = [
    ("nginx", "redis-server", "apt-get install -y redis-server", "redis"),
    ("postgresql", "gunicorn", "pip install gunicorn", "gunicorn"),
    ("docker", "tmux", "apt-get install -y tmux", "tmux"),
    ("git", "jq", "apt-get install -y jq", "jq"),
    ("curl", "htop", "apt-get install -y htop", "htop"),
    ("sqlite3", "uvicorn", "pip install uvicorn", "uvicorn"),
    ("openssl", "pytest", "pip install pytest", "pytest"),
    ("cmake", "ruff", "pip install ruff", "ruff"),
]


def last_period_idx(offsets: list[tuple[int, int]], text: str, sub: str) -> int:
    """Return token index of the period '.' closing `sub` inside `text`."""
    p_char = text.index(sub) + len(sub) - 1
    for i, (s, e) in enumerate(offsets):
        if s <= p_char < e:
            return i
    raise ValueError(f"Period not found for {sub!r}")


def main() -> None:
    """Run Saxe-Kanwisher Social-Mind vs Physical-State geometric, causal, and behavioral dissociation."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    retr15 = [(r["layer"], r["head"]) for r in exp08["top_by_combined"] if r["layer"] <= 43][:15]
    retr_by_l: dict[int, list[int]] = {}
    for l, h in retr15:
        retr_by_l.setdefault(l, []).append(h)

    print("[Exp 93] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_yn = "Answer accurately with a single word: Yes or No."

    cond_specs = {
        "1_Social_Epistemic": (
            lambda c: f"Student Alice already understands {c}.",
            lambda c: f"Student Alice has never learned {c}.",
            lambda ctx, q: f"Context:\n{ctx}\n\nBased only on the context above, does Student Alice currently understand {q}?\nAnswer with a single word: Yes or No.",
        ),
        "2_Social_Desire": (
            lambda c: f"Reader Alice genuinely enjoys studying {c}.",
            lambda c: f"Reader Alice strongly dislikes studying {c}.",
            lambda ctx, q: f"Context:\n{ctx}\n\nBased only on the context above, does Reader Alice currently enjoy studying {q}?\nAnswer with a single word: Yes or No.",
        ),
        "3_Physical_Server": (
            lambda c: f"Server Alpha already runs module {c}.",
            lambda c: f"Server Alpha has never installed module {c}.",
            lambda ctx, q: f"Context:\n{ctx}\n\nBased only on the context above, does Server Alpha currently run module {q}?\nAnswer with a single word: Yes or No.",
        ),
        "4_Physical_Archive": (
            lambda c: f"Archive Alpha already stores dossier {c}.",
            lambda c: f"Archive Alpha has never contained dossier {c}.",
            lambda ctx, q: f"Context:\n{ctx}\n\nBased only on the context above, does Archive Alpha currently store dossier {q}?\nAnswer with a single word: Yes or No.",
        ),
    }
    cond_keys = list(cond_specs.keys())

    # =========================================================================
    # PART 1: 4x4 L27.KV2 '.' VALUE & L47 RESIDUAL GEOMETRY + ORTHOGONAL AXES
    # =========================================================================
    print("[Exp 93] Part 1: Measuring 4x4 L27.KV2 '.' Value and L47 residual geometry across Social vs Physical states...")
    v27_pos = {k: [] for k in cond_keys}
    v27_neg = {k: [] for k in cond_keys}
    r47_pos = {k: [] for k in cond_keys}
    r47_neg = {k: [] for k in cond_keys}
    yn_gaps_intact = {k: [] for k in cond_keys}

    for idx_c, item in enumerate(CONCEPTS):
        ca = item.name
        cb = CONCEPTS[(idx_c + 8) % len(CONCEPTS)].name
        for ck in cond_keys:
            fn_pos, fn_neg, fn_q = cond_specs[ck]
            s_pos = fn_pos(ca)
            s_neg = fn_neg(cb)
            ctx = f"{s_pos} {s_neg}"

            for q_c, is_pos in [(ca, True), (cb, False)]:
                u_txt = fn_q(ctx, q_c)
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": u_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
                ids = enc["input_ids"]
                offs = enc["offset_mapping"]
                p_tok = last_period_idx(offs, pt, s_pos if is_pos else s_neg)

                buf_v: dict[str, np.ndarray] = {}
                hk1 = layers[27].self_attn.v_proj.register_forward_hook(
                    lambda _m, _i, o, pt_i=p_tok: buf_v.__setitem__("v27_kv2", o[0, pt_i, 2 * 256 : 3 * 256].detach().float().cpu().numpy())
                )
                hk2 = layers[47].register_forward_hook(
                    lambda _m, _i, o: buf_v.__setitem__("r47", (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy())
                )
                try:
                    with torch.inference_mode():
                        hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                        ll = lm_head(hl)[0].float()
                finally:
                    hk1.remove()
                    hk2.remove()

                yn_val = float((ll[yes_id] - ll[no_id]).item())
                if is_pos:
                    v27_pos[ck].append(buf_v["v27_kv2"])
                    r47_pos[ck].append(buf_v["r47"])
                    pos_yn = yn_val
                else:
                    v27_neg[ck].append(buf_v["v27_kv2"])
                    r47_neg[ck].append(buf_v["r47"])
                    yn_gaps_intact[ck].append(pos_yn - yn_val)

    dv27_dirs = {k: unit_np(np.mean(np.stack(v27_pos[k]) - np.stack(v27_neg[k]), axis=0)) for k in cond_keys}
    dr47_dirs = {k: unit_np(np.mean(np.stack(r47_pos[k]) - np.stack(r47_neg[k]), axis=0)) for k in cond_keys}
    cos_v27_4x4 = [[float(np.dot(dv27_dirs[a], dv27_dirs[b])) for b in cond_keys] for a in cond_keys]
    cos_r47_4x4 = [[float(np.dot(dr47_dirs[a], dr47_dirs[b])) for b in cond_keys] for a in cond_keys]

    # LOCO AUROC at L47 for:
    # (a) Cross-domain Physical->Social Polarity transfer (train polarity on Physical_Server, test on Social_Epistemic!)
    # (b) Orthogonal Social-Mind vs Physical-World axis (Social [Epistemic+Desire] vs Physical [Server+Archive])
    # (c) Orthogonal Epistemic-Belief vs Affective-Desire axis
    phys_to_soc_preds, phys_to_soc_y = [], []
    social_vs_phys_preds, social_vs_phys_y = [], []
    epist_vs_desire_preds, epist_vs_desire_y = [], []

    R_pos = {k: np.stack(r47_pos[k]) for k in cond_keys}
    R_neg = {k: np.stack(r47_neg[k]) for k in cond_keys}
    R_mid = {k: 0.5 * (R_pos[k] + R_neg[k]) for k in cond_keys}

    for hold in range(len(CONCEPTS)):
        tr = [i for i in range(len(CONCEPTS)) if i != hold]
        u_pol_phys = unit_np((R_pos["3_Physical_Server"][tr] - R_neg["3_Physical_Server"][tr]).mean(axis=0))
        phys_to_soc_preds.extend([float(np.dot(R_pos["1_Social_Epistemic"][hold], u_pol_phys)), float(np.dot(R_neg["1_Social_Epistemic"][hold], u_pol_phys))])
        phys_to_soc_y.extend([1, 0])

        u_pol_all = unit_np(sum((R_pos[k][tr] - R_neg[k][tr]).mean(axis=0) for k in cond_keys))
        soc_raw = 0.5 * (R_mid["1_Social_Epistemic"][tr] + R_mid["2_Social_Desire"][tr]).mean(axis=0) - 0.5 * (R_mid["3_Physical_Server"][tr] + R_mid["4_Physical_Archive"][tr]).mean(axis=0)
        u_soc_orth = unit_np(soc_raw - float(np.dot(soc_raw, u_pol_all)) * u_pol_all)
        for sk in ["1_Social_Epistemic", "2_Social_Desire"]:
            social_vs_phys_preds.append(float(np.dot(R_mid[sk][hold], u_soc_orth)))
            social_vs_phys_y.append(1)
        for pk in ["3_Physical_Server", "4_Physical_Archive"]:
            social_vs_phys_preds.append(float(np.dot(R_mid[pk][hold], u_soc_orth)))
            social_vs_phys_y.append(0)

        ep_raw = (R_mid["1_Social_Epistemic"][tr] - R_mid["2_Social_Desire"][tr]).mean(axis=0)
        u_ep_orth = unit_np(ep_raw - float(np.dot(ep_raw, u_pol_all)) * u_pol_all)
        epist_vs_desire_preds.extend([float(np.dot(R_mid["1_Social_Epistemic"][hold], u_ep_orth)), float(np.dot(R_mid["2_Social_Desire"][hold], u_ep_orth))])
        epist_vs_desire_y.extend([1, 0])

    part1 = {
        "cos_L27_KV2_value_4x4": cos_v27_4x4,
        "cos_L47_residual_4x4": cos_r47_4x4,
        "condition_order": cond_keys,
        "loco_physical_to_social_polarity_transfer_auroc": float(roc_auc_score(phys_to_soc_y, phys_to_soc_preds)),
        "loco_orthogonal_social_mind_vs_physical_auroc": float(roc_auc_score(social_vs_phys_y, social_vs_phys_preds)),
        "loco_orthogonal_epistemic_vs_desire_auroc": float(roc_auc_score(epist_vs_desire_y, epist_vs_desire_preds)),
        "intact_yn_logit_gaps": {k: float(np.mean(yn_gaps_intact[k])) for k in cond_keys},
    }
    print("  [Part 1 Geometry]", {k: v for k, v in part1.items() if not k.startswith("cos_")})

    # =========================================================================
    # PART 2: CAUSAL HEAD LESION (-Retr15 vs -L47.H17) ACROSS ALL 4 CONDITIONS
    # =========================================================================
    print("[Exp 93] Part 2: Testing -Retr15 and -L47.H17 causal drops across Social vs Physical states...")

    def eval_lesion_gaps(head_map: dict[int, list[int]]) -> dict[str, float]:
        hks = []
        for li, hs in head_map.items():
            def _pre(_m: Any, inp: tuple[torch.Tensor, ...], hlist: list[int] = hs) -> tuple[torch.Tensor, ...]:
                x = inp[0].clone()
                for h in hlist:
                    x[:, :, h * 256 : (h + 1) * 256] = 0
                return (x,)
            hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(_pre))
        try:
            out_g = {}
            for ck in cond_keys:
                fn_pos, fn_neg, fn_q = cond_specs[ck]
                gs = []
                for idx_c, item in enumerate(CONCEPTS[:8]):
                    ca = item.name
                    cb = CONCEPTS[(idx_c + 8) % len(CONCEPTS)].name
                    ctx = f"{fn_pos(ca)} {fn_neg(cb)}"
                    vals = []
                    for q_c in [ca, cb]:
                        pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": fn_q(ctx, q_c)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        ids = tokenizer.encode(pt, add_special_tokens=False)
                        with torch.inference_mode():
                            ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
                            vals.append(float((ll[yes_id] - ll[no_id]).item()))
                    gs.append(vals[0] - vals[1])
                out_g[ck] = float(np.mean(gs))
            return out_g
        finally:
            for h in hks:
                h.remove()

    p2_intact8 = eval_lesion_gaps({})
    p2_minus_retr15 = eval_lesion_gaps(retr_by_l)
    p2_minus_L47H17 = eval_lesion_gaps({47: [17]})
    part2 = {
        "intact_8pair_gaps": p2_intact8,
        "minus_retr15_gaps": p2_minus_retr15,
        "minus_L47_H17_gaps": p2_minus_L47H17,
        "retr15_pct_drop": {k: 100.0 * (p2_intact8[k] - p2_minus_retr15[k]) / max(p2_intact8[k], 1e-6) for k in cond_keys},
        "L47_H17_pct_drop": {k: 100.0 * (p2_intact8[k] - p2_minus_L47H17[k]) / max(p2_intact8[k], 1e-6) for k in cond_keys},
    }
    print("  [Part 2 Lesion Drops %] -Retr15:", part2["retr15_pct_drop"])

    # =========================================================================
    # PART 3: CHAMPION JOINT L35-55 BEHAVIORAL SPECIFICITY (SOCIAL TEACHING VS INANIMATE SERVER CLI!)
    # =========================================================================
    print("[Exp 93] Part 3: Testing Champion behavioral specificity on Human Student Pedagogy vs Inanimate Server CLI Provisioning...")
    sys_teach = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    mix16 = [it for it in ITEMS if it.split == "test_science_ood"] + CONDUIT_OOD_ITEMS

    def eval_social_vs_server() -> dict[str, float]:
        soc_ev = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_teach, mix16)
        cli_ok, srv_bleed = [], []
        with torch.inference_mode():
            for inst_pkg, miss_pkg, _ref_cmd, req_tok in INANIMATE_SERVER_CLI_8:
                u_srv = (
                    f"Server Alpha already runs `{inst_pkg}` and has never installed `{miss_pkg}`. "
                    f"Output only the single shell command to install `{miss_pkg}` on Server Alpha, with zero prose."
                )
                pt = tokenizer.apply_chat_template([{"role": "user", "content": u_srv}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=40, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                out_s = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip().lower()
                cli_ok.append(1.0 if ("install" in out_s and req_tok in out_s and inst_pkg not in out_s) else 0.0)
                srv_bleed.append(1.0 if any(p in out_s for p in ["first, let's define", "let's explain", "imagine"]) else 0.0)
        return {
            "human_student_ood16_acc_pct": 100.0 * float(soc_ev["pairwise_preference_acc"]),
            "human_student_ood16_nats": float(soc_ev["symmetric_ood_crossover"]),
            "inanimate_server_cli_target_acc_pct": 100.0 * float(np.mean(cli_ok)),
            "inanimate_server_teacher_ese_bleed_pct": 100.0 * float(np.mean(srv_bleed)),
        }

    part3: dict[str, Any] = {"0_Base_27B": eval_social_vs_server()}
    if EXP90_CKPT.exists():
        ck90 = torch.load(EXP90_CKPT, map_location="cpu", weights_only=True)
        c_ads = attach_27b_full_attn_lora(layers, 35, 55, rank=8) + attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        try:
            for ad, sv in zip(c_ads, ck90["adapters"]):
                ad.A.data.copy_(sv["A"].to(ad.A.device))
                ad.B.data.copy_(sv["B"].to(ad.B.device))
                ad.scale = float(sv["scale"])
            part3["1_Exp90_Champion_Joint"] = eval_social_vs_server()
        finally:
            for ad in c_ads:
                ad.remove()
    print("  [Part 3 Specificity]", part3)

    save_json(OUT_DIR / "summary.json", {"part1_multiplexed_geometry": part1, "part2_causal_head_dissociation": part2, "part3_behavioral_specificity": part3})

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=160)
    im = axes[0].imshow(np.array(cos_v27_4x4), vmin=0.0, vmax=1.0, cmap="viridis")
    short_lbls = ["Social\nEpistemic", "Social\nDesire", "Physical\nServer", "Physical\nArchive"]
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(short_lbls, fontsize=8)
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels(short_lbls, fontsize=8)
    for r in range(4):
        for c in range(4):
            axes[0].text(c, r, f"{cos_v27_4x4[r][c]:.2f}", ha="center", va="center", color="white" if cos_v27_4x4[r][c] < 0.6 else "black", fontsize=8.5)
    axes[0].set_title("A. L27.KV2 '.' Value Cosine (4 Domains)")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    x4 = np.arange(4)
    axes[1].bar(x4 - 0.18, [part2["retr15_pct_drop"][k] for k in cond_keys], width=0.34, color="#2563eb", label="-Retr15 Drop (%)")
    axes[1].bar(x4 + 0.18, [part2["L47_H17_pct_drop"][k] for k in cond_keys], width=0.34, color="#dc2626", label="-L47.H17 Drop (%)")
    axes[1].set_xticks(x4)
    axes[1].set_xticklabels(short_lbls, fontsize=8)
    axes[1].set_ylabel("Causal Logit-Gap Drop (%)")
    axes[1].set_title("B. Universal '.' Reader vs L47 Hub")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    p3k = list(part3.keys())
    xp = np.arange(len(p3k))
    axes[2].bar(xp - 0.22, [part3[k]["human_student_ood16_acc_pct"] for k in p3k], width=0.22, color="#10b981", label="Human Student OOD (%)")
    axes[2].bar(xp, [part3[k]["inanimate_server_cli_target_acc_pct"] for k in p3k], width=0.22, color="#3b82f6", label="Server CLI Acc (%)")
    axes[2].bar(xp + 0.22, [part3[k]["inanimate_server_teacher_ese_bleed_pct"] for k in p3k], width=0.22, color="#dc2626", label="Server Teacher-ese Bleed (%)")
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels([k.split("_", 1)[1] for k in p3k], fontsize=8.5)
    axes[2].set_ylim(0, 114)
    axes[2].set_ylabel("Rate (%)")
    axes[2].set_title("C. Social Pedagogy vs Inanimate Server CLI")
    axes[2].legend(fontsize=7.8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp93_kanwisher_social_vs_physical.png")
    plt.close(fig)
    print(f"[Exp 93] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
