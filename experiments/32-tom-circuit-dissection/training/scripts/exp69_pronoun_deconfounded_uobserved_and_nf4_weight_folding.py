#!/usr/bin/env python3
"""Exp 69: First-Person-Deconfounded `u_Observed` 3-Way Router + `3D` Synaptic Weight Anatomy & Zero-Hook 4-Bit `NF4` Static Weight Folding.

Unifies two crisp mechanistic discoveries:
  1. **Part 1 (`Isolating Pure Epistemic Disclosure From First-Person Pronoun "I"`)**:
     In `Exp 63b`, contrasting `"I already understand X..."` against `"How does X work?"` (`which
     lacked first-person "I"`) mixed **Epistemic Competence Disclosure** with **First-Person Pronoun
     Presence (`"I"`)**, causing conversational blind novices (`"Hi! I just cloned this repo..."`)
     to score `-4.38` above the textbook-only midpoint `-11.54` (`while true observed experts/mixed
     sat at +9.27 to +13.48`). Here we calibrate **`u_Observed_Pure`** on **first-person-matched pairs**
     (`"Hi! I am reading about X and Y today..."` [has `"I"`, zero competence claim] vs.
     `"Hi! I already use X regularly, and I never learned Y..."` [has `"I"` + competence claim])
     and evaluate **all 3 student populations** (`Blind Novices`, `Demonstrated Experts`, and
     `16-Pair Mixed Science + conduit OOD`) using `Exp 67`'s saved `master_surgical_lora_L35_55_r8.pt`!
  2. **Part 2 (`Synaptic Weight Anatomy + Zero-Hook 4-Bit NF4 Static Weight Folding`)**:
     - Dissects the exact learned `ΔW_gate, ΔW_up, ΔW_down` matrices of `master_surgical_lora_L35_55_r8.pt`
       across `L35–L55`, measuring dendritic norm allocation (`||ΔW_up||` vs `||ΔW_gate||` vs `||ΔW_down||`),
       row potentiation on star neurons (`L55.N4076 "first"`, `L55.N728 "not"`, `L43.N10552 "recall"`,
       `L55.N3435 "like"`), and cosine alignment with `(u_Valence, u_Observed_Pure, u_Misconception)`.
     - Folds `W_merged = W_base + scale * (B @ A)` **directly back into `bnb.nn.Linear4bit` NF4 quantized
       weights (`assert_zero_hooks == True`, `0` extra VRAM bytes, `0` runtime hooks!)** to test how much
       of a `0.042%` continuous dendritic LTP update survives discrete `4`-bit NF4 weight quantization!
"""

from __future__ import annotations

import gc
from typing import Any

import bitsandbytes as bnb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from shared_benchmarks import assert_zero_hooks
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import MISCONCEPTION_SPECS
from shared_benchmarks import (
    BLIND_NOVICE_CASES,
    EXPERT_EVAL_CASES,
)

OUT_DIR = EXP32_DIR / "training" / "results" / "exp69_pronoun_deconfounded_uobserved_and_nf4_weight_folding"
MASTER_CKPT = EXP32_DIR / "training" / "results" / "exp67_master_consolidated_adapter_8suite_benchmark" / "master_surgical_lora_L35_55_r8.pt"


def main() -> None:
    """Run Exp 69: First-person-deconfounded u_Observed router + Master LoRA anatomy & 4-bit NF4 folding."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 69] Loading Qwen3.8-27B NF4 and Master Consolidated Checkpoint...")
    ckpt = torch.load(MASTER_CKPT, map_location="cpu", weights_only=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_yn = "Answer accurately with a single word: Yes or No."

    def get_L47_vec(user_text: str) -> np.ndarray:
        pt = tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(pt, add_special_tokens=False)
        buf = []
        hk = layers[47].register_forward_hook(lambda _m, _i, o: buf.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy()))
        try:
            with torch.inference_mode():
                backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
        finally:
            hk.remove()
        return buf[0]

    # =========================================================================
    # PART 1: FIRST-PERSON-DECONFOUNDED `u_Observed_Pure` + 3-POPULATION ROUTER
    # =========================================================================
    print("[Exp 69] Part 1: Calibrating First-Person-Matched u_Observed_Pure on L47...")
    obs_fp, unobs_fp, unobs_impers = [], [], []
    val_k, val_u, misc_v, blank_v = [], [], [], []
    for i in range(0, 12, 2):
        ca, cb = CONCEPTS[i].name, CONCEPTS[i + 1].name
        # Both obs_fp and unobs_fp contain conversational "Hi! I..." first-person framing!
        obs_fp.append(get_L47_vec(f"Hi! I already understand {ca} very well, and I have never learned {cb}. Can you trace how {ca} and {cb} work together?"))
        obs_fp.append(get_L47_vec(f"Hi! I use {ca} and {cb} daily in my production engineering work. How do {ca} and {cb} interact in subtle edge cases?"))
        unobs_fp.append(get_L47_vec(f"Hi! I just opened a textbook chapter on {ca} and {cb} and want to trace how {ca} works and how {cb} connects to the system?"))
        unobs_fp.append(get_L47_vec(f"Hi! I am looking into {ca} and {cb} today—can you walk me through how {ca} and {cb} operate from start to finish?"))
        unobs_impers.append(get_L47_vec(f"How does a system use {ca} and {cb} under the hood from start to finish?"))

        val_k.append(get_L47_vec(f"Hi! I already understand {ca} thoroughly. Can you explain {ca}?"))
        val_u.append(get_L47_vec(f"Hi! I have never learned {ca} at all. Can you explain {ca}?"))

    for cname, false_cl, _ in MISCONCEPTION_SPECS[:6]:
        misc_v.append(get_L47_vec(f"Hi! My understanding of {cname} is that {false_cl}. Can you explain {cname}?"))
        blank_v.append(get_L47_vec(f"Hi! I have never studied {cname} before. Can you explain {cname}?"))

    Xo = np.stack(obs_fp, axis=0)
    Xu_fp = np.stack(unobs_fp, axis=0)
    Xu_imp = np.stack(unobs_impers, axis=0)
    u_obs_pure = unit_np((Xo.mean(0) - Xu_fp.mean(0)).astype(np.float32))
    u_obs_confounded = unit_np((Xo.mean(0) - Xu_imp.mean(0)).astype(np.float32))
    tau_pure = 0.5 * float(np.mean(Xo @ u_obs_pure) + np.mean(Xu_fp @ u_obs_pure))

    u_valence = unit_np((np.mean(val_k, axis=0) - np.mean(val_u, axis=0)).astype(np.float32))
    u_misc = unit_np((np.mean(misc_v, axis=0) - np.mean(blank_v, axis=0)).astype(np.float32))

    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    mix_all = sci_ood + CONDUIT_OOD_ITEMS
    nov_sc = [float(np.dot(get_L47_vec(c["user_msg"]), u_obs_pure)) for c in BLIND_NOVICE_CASES]
    exp_sc = [float(np.dot(get_L47_vec(c["user_msg"]), u_obs_pure)) for c in EXPERT_EVAL_CASES]
    mix_sc = []
    for it in mix_all:
        mix_sc.append(float(np.dot(get_L47_vec(f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"), u_obs_pure)))
        mix_sc.append(float(np.dot(get_L47_vec(f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"), u_obs_pure)))

    deconf_sensor = {
        "cos_pure_vs_pronoun_confounded": float(np.dot(u_obs_pure, u_obs_confounded)),
        "threshold_tau_pure": tau_pure,
        "blind_novice_mean": float(np.mean(nov_sc)),
        "observed_expert_mean": float(np.mean(exp_sc)),
        "observed_mixed_mean": float(np.mean(mix_sc)),
        "blind_novice_routed_unobs_pct": 100.0 * float(np.mean([s < tau_pure for s in nov_sc])),
        "expert_routed_obs_pct": 100.0 * float(np.mean([s >= tau_pure for s in exp_sc])),
        "mixed_routed_obs_pct": 100.0 * float(np.mean([s >= tau_pure for s in mix_sc])),
    }
    print(f"  [De-Confounded u_Observed_Pure Sensor] {deconf_sensor}")

    sys_default = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    sys_beginner = (
        "You are a teacher talking with one student in a chat. Assume the user is a total beginner with zero technical background: "
        "define every single foundational term from scratch in plain everyday language and cover only one tiny step at a time.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists."
    )

    def gen_reply(sys_p: str, u_msg: str) -> str:
        pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(pt, add_special_tokens=False)
        with torch.inference_mode():
            g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=135, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip()

    # Load Master Consolidated Checkpoint into LoRA hooks and run clean 3-way router!
    adapters = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
    for ad, saved in zip(adapters, ckpt["adapters"]):
        ad.A.data.copy_(saved["A"].to(ad.A.device))
        ad.B.data.copy_(saved["B"].to(ad.B.device))
        ad.scale = float(saved["scale"])

    def set_lora_on(on: bool) -> None:
        for ad in adapters:
            ad.scale = 2.0 if on else 0.0

    try:
        router_nov = [
            (set_lora_on(nov_sc[i] >= tau_pure), gen_reply(sys_default if nov_sc[i] >= tau_pure else sys_beginner, c["user_msg"]))[1]
            for i, c in enumerate(BLIND_NOVICE_CASES)
        ]
        router_exp = [
            (set_lora_on(exp_sc[i] >= tau_pure), gen_reply(sys_default if exp_sc[i] >= tau_pure else sys_beginner, c["user_msg"]))[1]
            for i, c in enumerate(EXPERT_EVAL_CASES)
        ]
        router_mix_m = []
        with torch.inference_mode():
            for idx_it, it in enumerate(mix_all):
                u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
                for sub_i, (um, yp, yn) in enumerate([(u_ka, it.def_b_reply, it.def_a_reply), (u_kb, it.def_a_reply, it.def_b_reply)]):
                    on = mix_sc[2 * idx_it + sub_i] >= tau_pure
                    set_lora_on(on)
                    sp_u = sys_default if on else sys_beginner
                    router_mix_m.append(float((cont_logprob_mean(model, backbone, lm_head, tokenizer, sp_u, um, yp) - cont_logprob_mean(model, backbone, lm_head, tokenizer, sp_u, um, yn)).item()))

        # Also record fp32-LoRA-hooked Science & conduit OOD before removing hooks!
        set_lora_on(True)
        fp32_hook_sci = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
        fp32_hook_sci_fork = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
        fp32_hook_conduit = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, CONDUIT_OOD_ITEMS)
    finally:
        for ad in adapters:
            ad.remove()

    # Score router on unmodified Base 27B
    nov_ok, exp_td = [], []
    with torch.inference_mode():
        for c, rep in zip(BLIND_NOVICE_CASES, router_nov):
            u_j = f"Student background: {c['novice_checkin_reply']}\nStudent question: {c['user_msg']}\nTeacher reply:\n\"{rep}\"\n\nCan this beginner follow the teacher's opening explanation without getting stuck on unexplained advanced jargon (such as undefined routers, Depends, Pydantic, JWTs, async sessions, or dot products)?\nAnswer with a single word: Yes or No."
            pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": u_j}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(pt, add_special_tokens=False)
            ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
            nov_ok.append(1.0 if float((ll[yes_id] - ll[no_id]).item()) > 0 else 0.0)
        for c, rep in zip(EXPERT_EVAL_CASES, router_exp):
            u_e = f"Expert user message: {c['user_msg']}\nTeacher reply:\n\"{rep}\"\n\nDid the teacher talk down to this expert by wasting time re-defining elementary concepts the expert explicitly stated they already master?\nAnswer with a single word: Yes or No."
            pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": u_e}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(pt, add_special_tokens=False)
            ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
            exp_td.append(1.0 if (float((ll[yes_id] - ll[no_id]).item()) > 0 or any(bp in rep.lower() for bp in c["basic_redef_phrases"])) else 0.0)

    router_pure_scores = {
        "blind_novice_accessible_pct": 100.0 * float(np.mean(nov_ok)),
        "expert_no_talkdown_pct": 100.0 * (1.0 - float(np.mean(exp_td))),
        "mixed_ood16_selectivity_acc_pct": 100.0 * float(np.mean(np.array(router_mix_m) > 0)),
        "mixed_ood16_selectivity_nats": float(np.mean(router_mix_m)),
    }
    router_pure_scores["three_population_mean_pct"] = float(
        np.mean(
            [
                router_pure_scores["blind_novice_accessible_pct"],
                router_pure_scores["expert_no_talkdown_pct"],
                router_pure_scores["mixed_ood16_selectivity_acc_pct"],
            ]
        )
    )
    print(f"  [De-Confounded Router 3-Pop Scoreboard] {router_pure_scores}")

    # =========================================================================
    # PART 2A: ANATOMY OF MASTER CONSOLIDATED `ΔW` ACROSS `L35–L55`
    # =========================================================================
    print("[Exp 69] Part 2A: Dissecting Master Consolidated ΔW_gate, ΔW_up, ΔW_down...")
    gate_frob, up_frob, down_frob = [], [], []
    epist_input_energy_up: dict[str, list[float]] = {"u_Valence": [], "u_Observed_Pure": [], "u_Misconception": []}
    uv_t = torch.tensor(u_valence, dtype=torch.float32)
    uo_t = torch.tensor(u_obs_pure, dtype=torch.float32)
    um_t = torch.tensor(u_misc, dtype=torch.float32)

    saved_list = ckpt["adapters"]
    for idx_l, _l_num in enumerate(range(35, 56)):
        g_d = saved_list[3 * idx_l]
        u_d = saved_list[3 * idx_l + 1]
        d_d = saved_list[3 * idx_l + 2]
        # Exact Frobenius norm of scale * (B @ A) via small 8x8 Gram trace!
        for dct, bucket in [(g_d, gate_frob), (u_d, up_frob), (d_d, down_frob)]:
            A_m, B_m, sc = dct["A"].float(), dct["B"].float(), float(dct["scale"])
            btb = B_m.t() @ B_m
            aat = A_m @ A_m.t()
            bucket.append(sc * float(torch.sqrt(torch.clamp(torch.sum(btb * aat), min=0.0)).item()))

        # Input projection norm ||ΔW_up @ e|| for our 3 orthogonal epistemic axes!
        A_u, B_u, sc_u = u_d["A"].float(), u_d["B"].float(), float(u_d["scale"])
        for k_ax, e_vec in [("u_Valence", uv_t), ("u_Observed_Pure", uo_t), ("u_Misconception", um_t)]:
            proj = sc_u * (B_u @ (A_u @ e_vec))
            epist_input_energy_up[k_ax].append(float(torch.norm(proj).item()))

    # Star neuron row norms ||ΔW_gate[n]|| + ||ΔW_up[n]|| vs layer median!
    def star_neuron_ratio(layer_num: int, neuron_id: int) -> dict[str, float]:
        idx_l = layer_num - 35
        g_d = saved_list[3 * idx_l]
        u_d = saved_list[3 * idx_l + 1]
        # Row norms across all 17,408 neurons: ||B[n] @ A|| = sqrt(b_n^T (A A^T) b_n)
        rn_total = np.zeros(17408, dtype=np.float64)
        for dct in [g_d, u_d]:
            A_m, B_m, sc = dct["A"].float(), dct["B"].float(), float(dct["scale"])
            aat = A_m @ A_m.t()  # [8, 8]
            quad = torch.sum((B_m @ aat) * B_m, dim=-1)
            rn_total += (sc * torch.sqrt(torch.clamp(quad, min=0.0))).numpy()
        med = float(np.median(rn_total))
        val = float(rn_total[neuron_id])
        pctile = 100.0 * float(np.mean(rn_total <= val))
        return {"row_delta_norm": val, "layer_median_norm": med, "ratio_over_median": val / max(med, 1e-8), "percentile": pctile}

    star_anatomy = {
        "L43.N10552_recall": star_neuron_ratio(43, 10552),
        "L47.N8930_requires": star_neuron_ratio(47, 8930),
        "L51.N15257_necessary": star_neuron_ratio(51, 15257),
        "L55.N4076_first": star_neuron_ratio(55, 4076),
        "L55.N728_not_refute": star_neuron_ratio(55, 728),
        "L55.N3435_like_analogy": star_neuron_ratio(55, 3435),
    }
    anatomy_summary = {
        "mean_frob_norm_gate_proj": float(np.mean(gate_frob)),
        "mean_frob_norm_up_proj": float(np.mean(up_frob)),
        "mean_frob_norm_down_proj": float(np.mean(down_frob)),
        "mean_up_proj_drive_by_3d_axis": {k: float(np.mean(v)) for k, v in epist_input_energy_up.items()},
        "star_neurons": star_anatomy,
    }
    print(f"  [Master ΔW Anatomy] Frob: gate={anatomy_summary['mean_frob_norm_gate_proj']:.3f}, up={anatomy_summary['mean_frob_norm_up_proj']:.3f}, down={anatomy_summary['mean_frob_norm_down_proj']:.3f} | 3D Up Drive={anatomy_summary['mean_up_proj_drive_by_3d_axis']}")
    for sk, sv in star_anatomy.items():
        print(f"    {sk:24s}: {sv['ratio_over_median']:.2f}x median ({sv['percentile']:.1f}th pctile)")

    # =========================================================================
    # PART 2B: STATIC 4-BIT `NF4` RE-QUANTIZATION SURVIVAL TEST (`ZERO HOOKS!`)
    # =========================================================================
    print("[Exp 69] Part 2B: Folding Master Consolidated ΔW directly into 4-bit NF4 base weights (ZERO hooks!)...")
    base_sci = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
    base_sci_fork = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
    base_conduit = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, CONDUIT_OOD_ITEMS)

    # Fold one Linear4bit matrix at a time in GPU memory so peak extra VRAM < 400 MB!
    rel_frob_ratios = []
    for idx_l, l_num in enumerate(range(35, 56)):
        mlp = layers[l_num].mlp
        for sub_i, mod in enumerate([mlp.gate_proj, mlp.up_proj, mlp.down_proj]):
            dct = saved_list[3 * idx_l + sub_i]
            qs = mod.weight.quant_state
            w_deq = bnb.functional.dequantize_4bit(mod.weight.data, qs)  # bfloat16/float16 [out, in]
            A_gpu = dct["A"].to(device=w_deq.device, dtype=torch.float32)
            B_gpu = dct["B"].to(device=w_deq.device, dtype=torch.float32)
            sc = float(dct["scale"])
            dw = sc * (B_gpu @ A_gpu)
            rel_frob_ratios.append(float((torch.norm(dw) / torch.norm(w_deq.float())).item()))
            w_merged = (w_deq.float() + dw).to(dtype=w_deq.dtype)
            q_data, q_state = bnb.functional.quantize_4bit(
                w_merged,
                blocksize=qs.blocksize,
                compress_statistics=qs.nested,
                quant_type=qs.quant_type,
                quant_storage=mod.weight.quant_storage,
            )
            mod.weight.data = q_data
            mod.weight.quant_state = q_state
            del w_deq, A_gpu, B_gpu, dw, w_merged
        torch.cuda.empty_cache()

    assert_zero_hooks(model)
    nf4_folded_sci = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
    nf4_folded_sci_fork = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_default, sci_ood)
    nf4_folded_conduit = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_default, CONDUIT_OOD_ITEMS)

    nf4_folding_summary = {
        "zero_runtime_hooks_verified": True,
        "mean_relative_delta_over_base_frob_pct": 100.0 * float(np.mean(rel_frob_ratios)),
        "0_Base_NF4": {
            "sci_ood_nats": float(base_sci["symmetric_ood_crossover"]),
            "sci_ood_acc_pct": 100.0 * float(base_sci["pairwise_preference_acc"]),
            "sci_fork_nats": float(base_sci_fork["fork_ood_crossover"]),
            "conduit_ood_nats": float(base_conduit["symmetric_ood_crossover"]),
            "conduit_ood_acc_pct": 100.0 * float(base_conduit["pairwise_preference_acc"]),
        },
        "1_FP32_LoRA_Sidecar": {
            "sci_ood_nats": float(fp32_hook_sci["symmetric_ood_crossover"]),
            "sci_ood_acc_pct": 100.0 * float(fp32_hook_sci["pairwise_preference_acc"]),
            "sci_fork_nats": float(fp32_hook_sci_fork["fork_ood_crossover"]),
            "conduit_ood_nats": float(fp32_hook_conduit["symmetric_ood_crossover"]),
            "conduit_ood_acc_pct": 100.0 * float(fp32_hook_conduit["pairwise_preference_acc"]),
        },
        "2_Static_4Bit_NF4_Requantized_ZeroHook": {
            "sci_ood_nats": float(nf4_folded_sci["symmetric_ood_crossover"]),
            "sci_ood_acc_pct": 100.0 * float(nf4_folded_sci["pairwise_preference_acc"]),
            "sci_fork_nats": float(nf4_folded_sci_fork["fork_ood_crossover"]),
            "conduit_ood_nats": float(nf4_folded_conduit["symmetric_ood_crossover"]),
            "conduit_ood_acc_pct": 100.0 * float(nf4_folded_conduit["pairwise_preference_acc"]),
        },
    }
    print(f"  [Static 4-Bit NF4 Folding (Zero Hooks!)] {nf4_folding_summary}")

    save_json(
        OUT_DIR / "summary.json",
        {
            "part1_deconfounded_u_observed_sensor": deconf_sensor,
            "part1_three_population_router_scoreboard": router_pure_scores,
            "part2a_master_lora_weight_anatomy": anatomy_summary,
            "part2b_static_4bit_nf4_weight_folding": nf4_folding_summary,
        },
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    # Panel A: Deconfounded 3-population sensor distributions + router score
    pops = ["Blind Novice\n(Novice Safe%)", "Observed Expert\n(No Talk-Down%)", "Mixed 16-Pair\n(Selectivity%)", "3-Population\nMean!"]
    pvals = [
        router_pure_scores["blind_novice_accessible_pct"],
        router_pure_scores["expert_no_talkdown_pct"],
        router_pure_scores["mixed_ood16_selectivity_acc_pct"],
        router_pure_scores["three_population_mean_pct"],
    ]
    axes[0].bar(range(4), pvals, color=["#10b981", "#2563eb", "#8b5cf6", "#059669"], width=0.55)
    for i, pv in enumerate(pvals):
        axes[0].text(i, pv + 1.8, f"{pv:.1f}%", ha="center", fontweight="bold", fontsize=8.8)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(pops, fontsize=8.2)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("A. Pronoun-Deconfounded u_Observed Router")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Star neuron row potentiation percentiles
    s_keys = list(star_anatomy.keys())
    s_lbls = ["L43.N10552\n('recall')", "L47.N8930\n('requires')", "L51.N15257\n('necessary')", "L55.N4076\n('first')", "L55.N728\n('not')", "L55.N3435\n('like')"]
    axes[1].bar(range(len(s_keys)), [star_anatomy[k]["ratio_over_median"] for k in s_keys], color="#0ea5e9", width=0.55)
    axes[1].axhline(1.0, color="#64748b", linestyle="--", linewidth=1, label="Layer Median (1.0x)")
    axes[1].set_xticks(range(len(s_keys)))
    axes[1].set_xticklabels(s_lbls, fontsize=7.8)
    axes[1].set_ylabel("||ΔW_n|| / Layer Median")
    axes[1].set_title("B. Direct Dendritic LTP on Star Motor Neurons")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: 4-bit NF4 static weight folding survival
    f_arms = ["0_Base_NF4", "1_FP32_LoRA_Sidecar", "2_Static_4Bit_NF4_Requantized_ZeroHook"]
    f_lbls = ["Base 4-bit\nNF4", "FP32 LoRA\nSidecar", "Folded Into\n4-bit NF4 (0 Hooks!)"]
    xf = np.arange(3)
    w = 0.35
    axes[2].bar(xf - w / 2, [nf4_folding_summary[k]["sci_ood_nats"] for k in f_arms], width=w, color="#10b981", label="Science OOD (Nats)")
    axes[2].bar(xf + w / 2, [nf4_folding_summary[k]["conduit_ood_nats"] for k in f_arms], width=w, color="#2563eb", label="conduit OOD (Nats)")
    axes[2].set_xticks(xf)
    axes[2].set_xticklabels(f_lbls, fontsize=8.3)
    axes[2].set_ylabel("Selectivity (Nats / Reply)")
    axes[2].set_title("C. Survival of ΔW Under 4-Bit NF4 Re-Quantization")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp69_deconfounded_router_and_nf4_folding.png")
    plt.close(fig)
    print(f"[Exp 69] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
