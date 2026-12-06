#!/usr/bin/env python3
"""Exp 99: Claude Shannon (`1948`) & Barber-Agakov (`2003`) Information-Theoretic Channel Capacity of a Single Punctuation `.` `KV` Slot (`8.00` Bits Multiplexed Onto `1` Token).

Quantifies in **exact out-of-sample Shannon bits** (`Barber-Agakov variational lower bound I(Y; X) >= H(Y) - H_q(Y|X)`)
how much structured Theory-of-Mind information `Qwen3.8-27B` packs simultaneously onto **one single
sentence-ending period token `.`** across `256` single-sentence stimuli (`16` Concepts × `2` Agents ×
`2` Competence Valences × `2` Evidence Modalities × `2` Affective Attitudes = **`8.00` independent
bits of ground-truth entropy**):
  - **Address Variables (`5.00` Bits Maximum)**:
    1. `Concept_ID` (`16` equiprobable concepts = `4.00` bits; decoded out-of-sample across held-out mental states)
    2. `Agent_ID` (`Alice` vs. `Bob` = `1.00` bit; decoded Leave-One-Concept-Out `LOCO`)
  - **Mental-State Payload Variables (`3.00` Bits Maximum)**:
    3. `Competence_Valence` (`Fluent` vs. `Unfamiliar` = `1.00` bit; `LOCO`)
    4. `Evidence_Modality` (`Proven on test problems` vs. `Self-reported verbally` = `1.00` bit; `LOCO`)
    5. `Affective_Stance` (`Genuinely enjoys` vs. `Finds stressful` = `1.00` bit; `LOCO`)

Measures exact cross-validated Barber-Agakov mutual information `I_BA(Y; Z)` (in bits) separately on:
  - **Period `192D × 4 = 768D` Non-Rotary Key (`k_proj` post-`k_norm`)**
  - **Period `256D × 4 = 1,024D` Value (`v_proj`)**
  - **Combined `(Key, Value)` Slot**
across `5` Full-Attention depths (`L03, L15, L27, L39, L51`)!
"""

from __future__ import annotations

import gc
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
)
from exp02_epistemic_belief_circuit import CONCEPTS

OUT_DIR = EXP32_DIR / "results" / "exp99_information_theoretic_channel_capacity_bits_per_period"


def barber_agakov_bits_cv(X: np.ndarray, y: np.ndarray, group_ids: np.ndarray, n_classes: int) -> tuple[float, float]:
    """Compute strictly out-of-sample Barber-Agakov MI lower bound (in bits) and accuracy via group holdout."""
    h_y = float(np.log2(n_classes))
    log2_probs = []
    correct = []
    unique_g = np.unique(group_ids)
    for g in unique_g:
        tr = group_ids != g
        te = group_ids == g
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        # PCA compression to top min(48, N_tr-1) components for fast, well-calibrated multinomial logistic fit
        u, s, vt = np.linalg.svd(X_tr, full_matrices=False)
        k = min(48, X_tr.shape[0] - 2, X_tr.shape[1])
        Z_tr = X_tr @ vt[:k].T
        Z_te = X_te @ vt[:k].T
        clf = LogisticRegression(C=0.25, max_iter=500)
        clf.fit(Z_tr, y[tr])
        probs = np.clip(clf.predict_proba(Z_te), 1e-12, 1.0)
        preds = np.argmax(probs, axis=-1)
        for idx_row, true_c in enumerate(y[te]):
            log2_probs.append(float(np.log2(probs[idx_row, true_c])))
            correct.append(1.0 if preds[idx_row] == true_c else 0.0)
    mi_bits = max(0.0, h_y + float(np.mean(log2_probs)))
    return mi_bits, 100.0 * float(np.mean(correct))


def main() -> None:
    """Measure 8.00-bit multi-attribute Shannon capacity on one period token's Key vs Value across L03..L51."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 99] Loading Qwen3.8-27B NF4...", flush=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, _ = get_text_layers(model)

    probe_layers = [3, 15, 27, 39, 51]
    keys_by_l = {l: [] for l in probe_layers}
    vals_by_l = {l: [] for l in probe_layers}

    y_concept, y_agent, y_valence, y_modality, y_affect, y_state16 = [], [], [], [], [], []

    print("[Exp 99] Extracting single-period '.' Key (non-RoPE 768D) & Value (1024D) across 256 5-factor stimuli...", flush=True)
    for c_idx, item in enumerate(CONCEPTS):
        cname = item.name
        s_id = 0
        for ag_i, ag_name in enumerate(["Alice", "Bob"]):
            for val_i in [0, 1]:
                for mod_i in [0, 1]:
                    for aff_i in [0, 1]:
                        # Construct one natural single clause ending in '.' carrying all 5 factors simultaneously
                        if mod_i == 1 and val_i == 1:
                            ev_phrase = f"solved every graded derivation on {cname} without a single mistake"
                        elif mod_i == 1 and val_i == 0:
                            ev_phrase = f"missed every graded derivation on {cname} from the very first step"
                        elif mod_i == 0 and val_i == 1:
                            ev_phrase = f"mentioned feeling familiar with {cname} from an old reading list"
                        else:
                            ev_phrase = f"mentioned never having encountered {cname} in any prior class"

                        aff_phrase = "genuinely enjoys exploring the subject" if aff_i == 1 else "finds the notation quite stressful"
                        clause = f"In the intake log, {ag_name} {ev_phrase} and {aff_phrase}."
                        pt = tokenizer.apply_chat_template([{"role": "user", "content": clause}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
                        ids = enc["input_ids"]
                        p_char = pt.index(clause) + len(clause) - 1
                        p_tok = next(i for i, (s, e) in enumerate(enc["offset_mapping"]) if s <= p_char < e)

                        buf_k: dict[int, np.ndarray] = {}
                        buf_v: dict[int, np.ndarray] = {}
                        hks = []
                        for l in probe_layers:
                            sa = layers[l].self_attn

                            def _hk_k(_m: Any, _i: Any, o: torch.Tensor, lid: int = l, kn: Any = sa.k_norm, pti: int = p_tok) -> None:
                                # o: [1, seq, 1024] -> [4, 256], apply k_norm, take non-RoPE dims [:, 64:] -> 768D!
                                kv4 = kn(o[0, pti].view(4, 256))[:, 64:].reshape(-1)
                                buf_k[lid] = kv4.detach().float().cpu().numpy()

                            def _hk_v(_m: Any, _i: Any, o: torch.Tensor, lid: int = l, pti: int = p_tok) -> None:
                                buf_v[lid] = o[0, pti].detach().float().cpu().numpy()

                            hks.append(sa.k_proj.register_forward_hook(_hk_k))
                            hks.append(sa.v_proj.register_forward_hook(_hk_v))
                        try:
                            with torch.inference_mode():
                                _ = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                        finally:
                            for h in hks:
                                h.remove()

                        for l in probe_layers:
                            keys_by_l[l].append(buf_k[l])
                            vals_by_l[l].append(buf_v[l])

                        y_concept.append(c_idx)
                        y_agent.append(ag_i)
                        y_valence.append(val_i)
                        y_modality.append(mod_i)
                        y_affect.append(aff_i)
                        y_state16.append(s_id)
                        s_id += 1

    del model
    gc.collect()
    torch.cuda.empty_cache()

    yc = np.array(y_concept)
    ya = np.array(y_agent)
    yv = np.array(y_valence)
    ym = np.array(y_modality)
    yf = np.array(y_affect)
    ys16 = np.array(y_state16)

    per_layer_info: dict[str, Any] = {}
    for l in probe_layers:
        Xk = np.stack(keys_by_l[l], axis=0)
        Xv = np.stack(vals_by_l[l], axis=0)
        Xkv = np.concatenate([Xk, Xv], axis=-1)

        rec_l: dict[str, Any] = {}
        for rep_name, Xmat in [("Key_768D", Xk), ("Value_1024D", Xv), ("Joint_KV_1792D", Xkv)]:
            # Concept (4 bits max): group holdout by state_16 (4 groups of 4 states) so all 16 concepts exist in train!
            c_bits, c_acc = barber_agakov_bits_cv(Xmat, yc, ys16 // 4, 16)
            # Agent, Valence, Modality, Affect (1 bit each): strict Leave-One-Concept-Out (group = yc // 2 -> 8 folds)
            fold_c = yc // 2
            a_bits, a_acc = barber_agakov_bits_cv(Xmat, ya, fold_c, 2)
            v_bits, v_acc = barber_agakov_bits_cv(Xmat, yv, fold_c, 2)
            m_bits, m_acc = barber_agakov_bits_cv(Xmat, ym, fold_c, 2)
            f_bits, f_acc = barber_agakov_bits_cv(Xmat, yf, fold_c, 2)

            addr_bits = c_bits + a_bits  # out of 5.00 bits
            payload_bits = v_bits + m_bits + f_bits  # out of 3.00 bits
            total_bits = addr_bits + payload_bits  # out of 8.00 bits
            rec_l[rep_name] = {
                "concept_4bit_mi": c_bits,
                "concept_16way_acc_pct": c_acc,
                "agent_1bit_mi": a_bits,
                "agent_acc_pct": a_acc,
                "valence_1bit_mi": v_bits,
                "valence_acc_pct": v_acc,
                "modality_1bit_mi": m_bits,
                "modality_acc_pct": m_acc,
                "affect_1bit_mi": f_bits,
                "affect_acc_pct": f_acc,
                "address_subtotal_bits_of_5": addr_bits,
                "payload_subtotal_bits_of_3": payload_bits,
                "total_multiplexed_bits_of_8": total_bits,
            }
        per_layer_info[f"L{l:02d}"] = rec_l
        print(
            f"  [L{l:02d}] Key={rec_l['Key_768D']['total_multiplexed_bits_of_8']:.2f}/8.00b (Addr {rec_l['Key_768D']['address_subtotal_bits_of_5']:.2f}/5, Pay {rec_l['Key_768D']['payload_subtotal_bits_of_3']:.2f}/3) | "
            f"Val={rec_l['Value_1024D']['total_multiplexed_bits_of_8']:.2f}/8.00b (Addr {rec_l['Value_1024D']['address_subtotal_bits_of_5']:.2f}/5, Pay {rec_l['Value_1024D']['payload_subtotal_bits_of_3']:.2f}/3) | "
            f"Joint={rec_l['Joint_KV_1792D']['total_multiplexed_bits_of_8']:.2f}/8.00b",
            flush=True,
        )

    save_json(OUT_DIR / "summary.json", {"ground_truth_entropy_bits": 8.0, "per_layer_shannon_capacity": per_layer_info})

    fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.9), dpi=160)
    lk = [f"L{l:02d}" for l in probe_layers]
    xs = np.arange(len(lk))

    axes[0].plot(xs, [per_layer_info[k]["Key_768D"]["total_multiplexed_bits_of_8"] for k in lk], "o-", lw=2.2, color="#2563eb", label="Period Key (768D Non-RoPE)")
    axes[0].plot(xs, [per_layer_info[k]["Value_1024D"]["total_multiplexed_bits_of_8"] for k in lk], "s-", lw=2.2, color="#dc2626", label="Period Value (1024D)")
    axes[0].plot(xs, [per_layer_info[k]["Joint_KV_1792D"]["total_multiplexed_bits_of_8"] for k in lk], "^-", lw=2.4, color="#10b981", label="Combined (Key, Value)")
    axes[0].axhline(8.0, color="black", ls="--", lw=1.0, label="Entropy Ceiling (8.00 bits)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(lk)
    axes[0].set_ylim(0, 8.6)
    axes[0].set_ylabel("Out-of-Sample Mutual Information (Bits)")
    axes[0].set_title("A. Total Shannon Bits on ONE '.' Token")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(xs, [per_layer_info[k]["Key_768D"]["address_subtotal_bits_of_5"] for k in lk], "o-", lw=2.2, color="#2563eb", label="Key: Address Bits (max 5.0)")
    axes[1].plot(xs, [per_layer_info[k]["Value_1024D"]["address_subtotal_bits_of_5"] for k in lk], "o--", lw=1.8, color="#93c5fd", label="Value: Address Bits")
    axes[1].plot(xs, [per_layer_info[k]["Value_1024D"]["payload_subtotal_bits_of_3"] for k in lk], "s-", lw=2.2, color="#dc2626", label="Value: Mental-State Bits (max 3.0)")
    axes[1].plot(xs, [per_layer_info[k]["Key_768D"]["payload_subtotal_bits_of_3"] for k in lk], "s--", lw=1.8, color="#fca5a5", label="Key: Mental-State Bits")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(lk)
    axes[1].set_ylim(0, 5.4)
    axes[1].set_ylabel("Decoded Information (Bits)")
    axes[1].set_title("B. Key (Address) vs Value (Payload) Division")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.25)

    r27 = per_layer_info["L27"]["Joint_KV_1792D"]
    attrs = ["Concept\n(4.0b)", "Agent\n(1.0b)", "Valence\n(1.0b)", "Modality\n(1.0b)", "Affect\n(1.0b)"]
    vals_27 = [r27["concept_4bit_mi"], r27["agent_1bit_mi"], r27["valence_1bit_mi"], r27["modality_1bit_mi"], r27["affect_1bit_mi"]]
    max_27 = [4.0, 1.0, 1.0, 1.0, 1.0]
    xb = np.arange(5)
    axes[2].bar(xb, max_27, width=0.52, color="#e2e8f0", label="Entropy Ceiling")
    axes[2].bar(xb, vals_27, width=0.52, color=["#2563eb", "#3b82f6", "#10b981", "#8b5cf6", "#f59e0b"], label="Decoded Bits @ L27 '.'")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(attrs, fontsize=8)
    axes[2].set_ylabel("Bits on L27 '.' KV Slot")
    axes[2].set_title("C. 5-Factor Multiplexed Breakdown at L27")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp99_shannon_bits_per_period.png")
    plt.close(fig)
    print(f"[Exp 99] Saved -> {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
