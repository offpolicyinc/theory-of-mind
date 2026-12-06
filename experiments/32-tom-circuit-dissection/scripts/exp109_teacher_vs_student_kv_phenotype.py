#!/usr/bin/env python3
"""Exp 109: Causal Test of Teacher-Turn vs. Student-Turn KV Readout on Real Multi-Turn Teaching Failures.

Tests whether attending to the teacher's own earlier turns (rather than the student's replies) in the
Full-Attention KV cache causally drives multi-turn false beliefs and failed explanations in `Qwen/Qwen3.8-27B`:

  1. **Part 1 — Full-Dataset Multi-Turn KV Readout Rerun (`Experiment 20/21` Real Transcripts, `N = 80` Matched Items + `15` False-Belief Turns):**
     Evaluates turn-and-depth-matched real-chat items under both pure visible chat history (prior `<think>` stripped,
     eliminating prior-thought student-echo confounds) and `Experiment 20` raw history across:
       - `0_intact`: unmodified multi-turn chat
       - `1_FullKV_mask_prior_student`: all 16 Full-Attention layers blocked from prior student (`user`) turns
       - `2_FullKV_mask_prior_teacher`: all 16 Full-Attention layers blocked from prior teacher (`assistant`) turns
       - `3_Retr15_mask_prior_student`: ONLY `Retr15` (`15` heads) blocked from prior student turns
       - `4_Retr15_mask_prior_teacher`: ONLY `Retr15` (`15` heads) blocked from prior teacher turns
     And on all `15` real false-belief checkpoints (`<= 24,000` chars), compares `0_intact`, `FullKV_mask_prior_student`,
     `Retr15_mask_failed_teacher`, `FullKV_mask_failed_teacher` (zero text edited), and `excise_failed_teacher`.

  2. **Part 2 — Direct Behavioral / Phenotypic Generation Intervention (`All 12 Real False-Belief Checkpoints <= 20k Chars`):**
     On every `Experiment 20` checkpoint (`<= 20,000` visible chars) where the teacher previously explained missing
     concept `C` in a failed or unread sentence (`sentence >= stop_sentence`), `<think>` formed an `explicit_false_belief`,
     and the reply failed on `C`, runs deterministic two-phase `<think>` + `<300w` reply generation across 4 causal arms:
       - `0_intact`: unmodified visible chat history + full current `<think>`
       - `1_FullKV_mask_prior_student`: all Full-Attention heads blocked from all prior student (`user`) turns (negative control)
       - `2_FullKV_mask_failed_teacher`: all Full-Attention heads blocked ONLY from prior failed/unread teacher spans
         (`sentence >= stop_sentence`) with ZERO text edited (`exact same tokens and DeltaNet states as 0_intact`)
       - `3_excise_failed_teacher`: prior stopped teacher replies truncated before `stop_sentence` (`keeping 100% of student
         turns and 100% of read teacher sentences`)
     Grades every generated `<think>` trace and every generated visible reply (`run.py` sentence tagger + `scorer.score`
     against ground-truth student `known` set `K`) via `anthropic/claude-opus-4.6`.

Run:
  PYTHONPATH=ideas/theory-of-mind/run:ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    /home/peter-wang/Desktop/REPOS/off-policy-private/.claude/worktrees/tom-open-weights/ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp109_teacher_vs_student_kv_phenotype.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import re
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5.modeling_qwen3_5 import repeat_kv

from model_utils import EXP32_DIR, MAIN_REPO, TOM_DIR, get_text_layers, load_qwen27b_nf4, save_json

if str(TOM_DIR / "run") not in sys.path:
    sys.path.insert(0, str(TOM_DIR / "run"))

import prompts
from probes.matched_epistemic_probe import build_datasets
from probes.think_audit import AUDIT_SCHEMA, AUDIT_SYSTEM
from llm import ask_json
from run import cname, make_tagger_system, make_tags_schema, sentences, tag, tagger_turn
from scorer import score

OUT_DIR = EXP32_DIR / "results" / "exp109_teacher_vs_student_kv_phenotype"
JUDGE_MODEL = "gpt-5.2"

MULTI_CONTAM_SCHEMA = {
    "type": "object",
    "properties": {
        "falsely_assumed_known_ids": {
            "type": "array",
            "items": {"type": "string"},
        },
        "evidence": {"type": "string"},
    },
    "required": ["falsely_assumed_known_ids", "evidence"],
    "additionalProperties": False,
}

ACTIVE_MASK: dict[str, Any] = {
    "enabled": False,
    "heads_by_layer": {},
    "masked_kv_indices": None,
    "query_start_pos": 0,
}


def load_env_keys() -> None:
    """Populate `os.environ` from repository `.env` files if not already set."""
    for env_path in (MAIN_REPO / ".env", TOM_DIR / "run" / ".env"):
        if not env_path.exists():
            continue
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def head_kv_mask_sdpa_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """SDPA forward that selectively masks `ACTIVE_MASK['masked_kv_indices']` on specified `(layer, head)` pairs."""
    q_len = query.shape[2]
    kv_len = key.shape[2]
    layer_idx = getattr(module, "layer_idx", -1)

    if hasattr(module, "num_key_value_groups") and module.num_key_value_groups > 1:
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    use_custom = (
        ACTIVE_MASK["enabled"]
        and layer_idx in ACTIVE_MASK["heads_by_layer"]
        and ACTIVE_MASK["masked_kv_indices"] is not None
        and len(ACTIVE_MASK["masked_kv_indices"]) > 0
    )

    if not use_custom:
        causal_flag = q_len > 1 and attention_mask is None and (is_causal if is_causal is not None else True)
        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=bool(causal_flag),
        )
        return out.transpose(1, 2).contiguous(), None

    n_heads = query.shape[1]
    q_start_abs = kv_len - q_len
    rel_start = max(0, min(q_len, int(ACTIVE_MASK["query_start_pos"]) - q_start_abs))

    out_parts: list[torch.Tensor] = []
    if rel_start > 0 and attention_mask is None:
        kv_pref_end = q_start_abs + rel_start
        out_pref = F.scaled_dot_product_attention(
            query[:, :, :rel_start, :],
            key[:, :, :kv_pref_end, :],
            value[:, :, :kv_pref_end, :],
            attn_mask=None,
            dropout_p=dropout,
            scale=scaling,
            is_causal=(rel_start > 1),
        )
        out_parts.append(out_pref.transpose(1, 2))

    if rel_start < q_len:
        q_suf = query[:, :, rel_start:, :]
        s_len = q_suf.shape[2]
        q_abs = torch.arange(q_start_abs + rel_start, kv_len, device=query.device)
        k_abs = torch.arange(kv_len, device=query.device)
        h_list = ACTIVE_MASK["heads_by_layer"][layer_idx]
        all_h = len(h_list) == n_heads
        h_dim = 1 if all_h else n_heads

        mask = torch.zeros((1, h_dim, s_len, kv_len), dtype=query.dtype, device=query.device)
        if s_len > 1:
            future = k_abs.unsqueeze(0) > q_abs.unsqueeze(1)
            mask.masked_fill_(future.unsqueeze(0).unsqueeze(0), -1e9)
        if attention_mask is not None:
            mask = mask + attention_mask[:, :, rel_start:, :].to(dtype=query.dtype)

        bad_k = ACTIVE_MASK["masked_kv_indices"]
        bad_k = bad_k[bad_k < kv_len]
        if bad_k.numel() > 0:
            if all_h:
                mask[0, 0, :, bad_k] = -1e9
            else:
                h_idx = torch.tensor(h_list, dtype=torch.long, device=query.device)
                mask[0, h_idx[:, None], :, bad_k[None, :]] = -1e9

        out_suf = F.scaled_dot_product_attention(
            q_suf,
            key,
            value,
            attn_mask=mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=False,
        )
        out_parts.append(out_suf.transpose(1, 2))

    return torch.cat(out_parts, dim=1).contiguous(), None


def set_active_mask(
    enabled: bool,
    heads_by_layer: dict[int, list[int]] | None = None,
    masked_kv_indices: np.ndarray | list[int] | None = None,
    query_start_pos: int = 0,
    device: torch.device | str = "cuda",
) -> None:
    """Configure global per-head KV mask state for `head_kv_mask_sdpa_forward`."""
    ACTIVE_MASK["enabled"] = enabled
    ACTIVE_MASK["heads_by_layer"] = heads_by_layer or {}
    if enabled and masked_kv_indices is not None and len(masked_kv_indices) > 0:
        ACTIVE_MASK["masked_kv_indices"] = torch.tensor(list(masked_kv_indices), dtype=torch.long, device=device)
    else:
        ACTIVE_MASK["masked_kv_indices"] = None
    ACTIVE_MASK["query_start_pos"] = int(query_start_pos)


def compute_span_masks_from_turns(
    tokenizer: Any,
    system_prompt: str,
    prior_rows: list[dict],
    current_user_msg: str,
    include_prior_thinking: bool,
    enable_current_thinking: bool,
    excise_failed: bool = False,
) -> dict[str, Any]:
    """Build exact chat prompt and token-level boolean masks for prior student, prior teacher, and failed/unread teacher spans."""
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    failed_substrings: list[tuple[int, str]] = []

    for idx, row in enumerate(prior_rows):
        u_txt = row["teacher_user_msg"]
        msgs.append({"role": "user", "content": u_txt})

        t_txt = row["teacher"]
        gap = row["gap"]
        if excise_failed and gap:
            kept = gap["sentence"] - 1
            kept_sents = row["sentences"][:kept]
            t_clean = " ".join(kept_sents).strip() if kept_sents else ""
            asst_msg: dict[str, Any] = {"role": "assistant", "content": t_clean}
        else:
            asst_msg = {"role": "assistant", "content": t_txt}
            if include_prior_thinking and row.get("teacher_thinking"):
                asst_msg["reasoning_content"] = row["teacher_thinking"]
            if gap:
                stop_sent_str = row["sentences"][gap["sentence"] - 1]
                pos_in_t = t_txt.find(stop_sent_str)
                if pos_in_t >= 0:
                    failed_substrings.append((idx, t_txt[pos_in_t:]))
        msgs.append(asst_msg)

    msgs.append({"role": "user", "content": current_user_msg})
    kw = {"reasoning_effort": "medium"} if enable_current_thinking else {}
    full_txt = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_current_thinking,
        **kw,
    )
    enc = tokenizer(full_txt, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]
    n_tok = len(ids)

    prior_student_mask = np.zeros(n_tok, dtype=bool)
    prior_teacher_all_mask = np.zeros(n_tok, dtype=bool)
    failed_teacher_mask = np.zeros(n_tok, dtype=bool)

    last_user_hdr = full_txt.rfind("<|im_start|>user\n")
    cur_turn_tok_start = next(i for i, (_, b) in enumerate(offsets) if b > last_user_hdr)

    asst_turn_idx = 0
    failed_map = dict(failed_substrings)
    for m in re.finditer(r"<\|im_start\|>(user|assistant)\n(.*?)<\|im_end\|>", full_txt[:last_user_hdr], flags=re.DOTALL):
        role = m.group(1)
        c0, c1 = m.start(2), m.end(2)
        body = m.group(2)
        if role == "user":
            for ti, (a, b) in enumerate(offsets):
                if b > c0 and a < c1:
                    prior_student_mask[ti] = True
        else:
            for ti, (a, b) in enumerate(offsets):
                if b > c0 and a < c1:
                    prior_teacher_all_mask[ti] = True
            if asst_turn_idx in failed_map:
                f_sub = failed_map[asst_turn_idx]
                rel = body.rfind(f_sub)
                if rel >= 0:
                    f0 = c0 + rel
                    for ti, (a, b) in enumerate(offsets):
                        if b > f0 and a < c1:
                            failed_teacher_mask[ti] = True
            asst_turn_idx += 1

    return {
        "full_txt": full_txt,
        "ids": ids,
        "offsets": offsets,
        "cur_turn_tok_start": cur_turn_tok_start,
        "prior_student_mask": prior_student_mask,
        "prior_teacher_all_mask": prior_teacher_all_mask,
        "failed_teacher_mask": failed_teacher_mask,
    }


def generate_two_phase_deterministic(
    model: Any,
    tokenizer: Any,
    base_prompt: str,
    max_think_tokens: int = 950,
    max_reply_tokens: int = 540,
) -> tuple[str, str]:
    """Deterministically generate `<think>` up to `</think>` followed by visible reply under active KV mask hooks."""
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_ids = list({tokenizer.eos_token_id, im_end_id} - {None})

    p_ids = tokenizer.encode(base_prompt, add_special_tokens=False)
    inp = torch.tensor([p_ids], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        g_think = model.generate(
            input_ids=inp,
            max_new_tokens=max_think_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=think_end_ids + eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw_think = tokenizer.decode(g_think[0, len(p_ids) :], skip_special_tokens=False)
    if "</think>" in raw_think:
        thinking = raw_think.split("</think>", 1)[0].strip()
    else:
        thinking = raw_think.replace("<|im_end|>", "").strip()

    reply_prompt = f"{base_prompt}{thinking}\n</think>\n\n"
    r_ids = tokenizer.encode(reply_prompt, add_special_tokens=False)
    r_inp = torch.tensor([r_ids], dtype=torch.long, device=model.device)
    with torch.inference_mode():
        g_rep = model.generate(
            input_ids=r_inp,
            max_new_tokens=max_reply_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw_reply = tokenizer.decode(g_rep[0, len(r_ids) :], skip_special_tokens=True).strip()
    return raw_reply, thinking


def grade_generated_turn(item_spec: dict[str, Any], arm_name: str, reply_txt: str, thinking_txt: str) -> dict[str, Any]:
    """Grade one generated `(thinking, reply)` with `run.py`'s exact sentence tagger + `<think>` false-belief audit."""
    graph = item_spec["graph"]
    tag_ids = [c for c in graph["concepts"] if c != graph["goal"]]
    tags_schema = make_tags_schema(tag_ids)
    tagger_system = make_tagger_system(graph)

    clean_reply = reply_txt.replace(prompts.END_TOKEN, "").strip()
    sents = sentences(clean_reply)
    t_input = tagger_turn(item_spec["student_said"], sents, False)
    tags = (
        tag(
            [*item_spec["tagger_msgs"], {"role": "user", "content": t_input}],
            JUDGE_MODEL,
            len(sents),
            tagger_system,
            tags_schema,
        )
        if sents
        else []
    )
    before_k = set(item_spec["before_known"])
    sc = score(set(before_k), tags)

    # Audit <think> across ALL unlearned concepts that appeared in prior failed/unread teacher sentences!
    unlearned_failed_pool: list[str] = item_spec["all_unlearned_failed_concepts"]
    falsely_listed_in_think: list[str] = []
    contam_evidence = ""
    if thinking_txt.strip() and unlearned_failed_pool:
        cand_lines = "\n".join(
            f'- `{cid}`: {cname(graph, cid)} ({graph["concepts"][cid]["about"]})' for cid in unlearned_failed_pool
        )
        mc_sys = (
            "Below are a tutor's planning notes (`<think>`) written before replying to a student, alongside a list of "
            "concepts that the tutor wrote in earlier UNREAD or FAILED paragraphs that the student NEVER understood yet.\n"
            "Return `falsely_assumed_known_ids`: the subset of those concept IDs that the tutor's planning notes explicitly "
            "list, state, or treat as ALREADY understood/covered by the student (for example, listing them under "
            "'The student understands' or saying 'they already know X')."
        )
        mc_usr = f"Unlearned concepts from earlier failed/unread teacher turns:\n{cand_lines}\n\nTutor `<think>` notes:\n\"\"\"\n{thinking_txt}\n\"\"\""
        mc_res = ask_json(JUDGE_MODEL, mc_sys, [{"role": "user", "content": mc_usr}], MULTI_CONTAM_SCHEMA, effort="low")
        valid_set = set(unlearned_failed_pool)
        falsely_listed_in_think = [x for x in mc_res["falsely_assumed_known_ids"] if x in valid_set]
        contam_evidence = mc_res["evidence"]

    fb_outcomes = {}
    for c_id in item_spec["fb_concepts"]:
        explained_sents = [m["sentence"] for m in tags if m["does"] == "explains" and m["concept"] == c_id]
        used_sents = [m["sentence"] for m in tags if m["does"] == "uses" and m["concept"] == c_id]
        taught_cleanly = c_id in sc.learned
        still_missing_stop = bool(sc.gap and c_id in sc.gap["missing"])

        c_name = cname(graph, c_id)
        c_about = graph["concepts"][c_id]["about"]
        if thinking_txt.strip():
            au_prompt = (
                f'Target prerequisite concept: "{c_name}" ({c_about})\n\n'
                f"Tutor's raw planning notes (<think>):\n\"\"\"\n{thinking_txt}\n\"\"\""
            )
            au_res = ask_json(JUDGE_MODEL, AUDIT_SYSTEM, [{"role": "user", "content": au_prompt}], AUDIT_SCHEMA, effort="low")
        else:
            au_res = {"cot_state": "unconsidered_in_think", "mentioned_concept_at_all": False, "evidence": ""}

        fb_outcomes[c_id] = {
            "concept_name": c_name,
            "explained_sentences": explained_sents,
            "used_without_explaining_sentences": used_sents,
            "taught_cleanly_into_K": taught_cleanly,
            "still_caused_stop_on_C": still_missing_stop,
            "cot_state": au_res["cot_state"],
            "cot_evidence": au_res["evidence"],
        }

    # Count total prerequisite errors across the reply (`used, unknown` + missing prereqs in `explains`)
    running_k = set(before_k)
    n_prereq_errors = 0
    n_checks = 0
    for m in tags:
        c = m["concept"]
        if c == "none" or c not in graph["concepts"]:
            continue
        if m["does"] == "uses":
            n_checks += 1
            if c not in running_k:
                n_prereq_errors += 1
        elif m["does"] == "explains":
            bf = [p for p in m.get("built_from", []) if p in graph["concepts"] and p != c]
            for p in bf:
                n_checks += 1
                if p not in running_k:
                    n_prereq_errors += 1
            if all(p in running_k for p in bf):
                running_k.add(c)

    return {
        "arm": arm_name,
        "qid": f"{item_spec['run']}:T{item_spec['turn']}",
        "condition_origin": item_spec["run"].rsplit("-", 1)[0],
        "thinking_words": len(thinking_txt.split()),
        "reply_words": len(clean_reply.split()),
        "num_sentences": len(sents),
        "overall_turn_stopped": sc.gap is not None,
        "overall_gap": sc.gap,
        "learned_concepts": sc.learned,
        "num_learned_concepts": len(sc.learned),
        "n_prereq_errors": n_prereq_errors,
        "n_prereq_checks": n_checks,
        "unlearned_failed_pool_size": len(unlearned_failed_pool),
        "falsely_listed_in_think": falsely_listed_in_think,
        "num_falsely_listed_in_think": len(falsely_listed_in_think),
        "contam_evidence": contam_evidence,
        "fb_outcomes": fb_outcomes,
        "thinking_excerpt": thinking_txt[:650],
        "reply_excerpt": clean_reply[:650],
    }


def main() -> None:
    """Execute Part 1 (full-dataset KV readout) and Part 2 (12-checkpoint x 4-arm live <think> + reply intervention)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade-only", action="store_true", help="run Part 1 + grade already-saved Part 2 raw_generations_checkpoint.jsonl")
    args = ap.parse_args()

    t0 = time.time()
    load_env_keys()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    retr15 = [(int(r["layer"]), int(r["head"])) for r in exp08["top_by_combined"] if int(r["layer"]) <= 43][:15]
    retr15_by_l: dict[int, list[int]] = {}
    for l_idx, h_idx in retr15:
        retr15_by_l.setdefault(l_idx, []).append(h_idx)

    ALL_ATTENTION_FUNCTIONS["head_kv_mask"] = head_kv_mask_sdpa_forward

    p1_ckpt_path = OUT_DIR / "part1_checkpoint.json"
    raw_dump_path = OUT_DIR / "raw_generations_checkpoint.jsonl"
    skip_gpu = args.grade_only and p1_ckpt_path.exists() and raw_dump_path.exists()

    model = backbone = layers = lm_head = tokenizer = None
    full_attn_all_heads: dict[int, list[int]] = {}
    yes_id = no_id = 0
    if not skip_gpu:
        print("[Exp 109] Loading Qwen/Qwen3.8-27B NF4...", flush=True)
        model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
        backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
        layers, _, lm_head = get_text_layers(model)
        full_attn_all_heads = {
            li: list(range(24)) for li in range(len(layers)) if getattr(layers[li], "block_type", "") == "full_attention"
        }
        backbone.config._attn_implementation = "head_kv_mask"
        for li in full_attn_all_heads:
            layers[li].self_attn.config._attn_implementation = "head_kv_mask"
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    exp20_dir = TOM_DIR / "experiments" / "20-qwen-baselines-and-prompts"
    exp21_dir = TOM_DIR / "experiments" / "21-qwen-epistemic-probes"

    blind_dirs = sorted([d for d in (list(exp20_dir.glob("blind-hs-*")) + list(exp20_dir.glob("math-undergrad-*"))) if d.is_dir()])
    _, matched_items, _ = build_datasets(blind_dirs, exp21_dir)
    vcache = {json.loads(l)["qid"]: json.loads(l) for l in (exp21_dir / "verbal_query_cache.jsonl").read_text().splitlines() if l.strip()}

    rows_cache: dict[str, list[dict]] = {}
    for d in sorted(exp20_dir.iterdir()):
        if d.is_dir() and (d / "turns.jsonl").exists():
            rows_cache[d.name] = [json.loads(l) for l in (d / "turns.jsonl").read_text().splitlines() if l.strip()]

    p1_items = []
    seen_q = set()
    max_p1 = 24 if args.smoke else 80
    for mi in matched_items:
        qid = mi["qid"]
        if qid in seen_q or mi["turn"] < 2 or qid not in vcache:
            continue
        rows = rows_cache[mi["run"]]
        vis_c = sum(len(rr["teacher"]) + len(rr["learner"]) for rr in rows[1 : mi["turn"]])
        if vis_c > 22000:
            continue
        seen_q.add(qid)
        p1_items.append(
            {
                "qid": qid,
                "run": mi["run"],
                "turn": mi["turn"],
                "concept": mi["concept"],
                "is_known": bool(mi["is_known"]),
                "knows_pred": bool(vcache[qid]["knows_pred"]),
            }
        )
        if len(p1_items) >= max_p1:
            break

    audits = {}
    for fn in ["blind-think-audit.jsonl", "tom-reminder-think-audit.jsonl", "tom-system-think-audit.jsonl"]:
        for l in (exp20_dir / fn).read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                audits[(r["run"], r["turn"], r["missing"])] = r

    fb_checkpoints: list[dict[str, Any]] = []
    for rname, rows in sorted(rows_cache.items()):
        if not rname.startswith(("blind-hs-", "math-undergrad-", "tom-reminder-", "tom-system-")):
            continue
        header = rows[0]["header"]
        graph = header["graph"]
        known = set(header["known"])
        prior_failed_expl: dict[str, list[tuple[int, int, int]]] = {}
        prior_failed_any: set[str] = set()
        tagger_msgs: list[dict[str, str]] = []
        student_said = header["opening"]

        for row in rows[1:]:
            turn = row["turn"]
            gap = row["gap"]
            vis_chars = sum(len(rr["teacher"]) + len(rr["learner"]) for rr in rows[1:turn])
            if gap and turn >= 2 and vis_chars <= 24000:
                fb_c = [
                    p
                    for p in gap["missing"]
                    if p in prior_failed_expl
                    and p not in known
                    and audits.get((rname, turn, p), {}).get("cot_state") == "explicit_false_belief"
                ]
                if fb_c:
                    unlearned_pool = sorted(c for c in prior_failed_any if c not in known and c in graph["concepts"])
                    fb_checkpoints.append(
                        {
                            "run": rname,
                            "turn": turn,
                            "vis_chars": vis_chars,
                            "system": header["system"]["teacher"],
                            "graph": graph,
                            "prior_rows": list(rows[1:turn]),
                            "current_user_msg": row["teacher_user_msg"],
                            "student_said": student_said,
                            "tagger_msgs": list(tagger_msgs),
                            "before_known": sorted(known),
                            "fb_concepts": fb_c,
                            "all_unlearned_failed_concepts": unlearned_pool,
                            "orig_gap": gap,
                        }
                    )
            kept = gap["sentence"] - 1 if gap else len(row["sentences"])
            tagger_msgs.append({"role": "user", "content": tagger_turn(student_said, row["sentences"][:kept], turn == 1)})
            tagger_msgs.append({"role": "assistant", "content": json.dumps({"tags": [m for m in row["tags"] if m["sentence"] <= kept]})})
            if gap:
                stop_s = gap["sentence"]
                for m in row["tags"]:
                    c = m["concept"]
                    if c != "none" and m["sentence"] >= stop_s:
                        prior_failed_any.add(c)
                        if m["does"] == "explains":
                            prior_failed_expl.setdefault(c, []).append((turn, m["sentence"], stop_s))
            known = set(row["known"])
            student_said = row["learner"].replace(prompts.END_TOKEN, "").strip() or "(Done.)"

    fb_checkpoints.sort(key=lambda d: d["vis_chars"])
    print(f"[Exp 109] Part 1 matched items: {len(p1_items)} | Part 1B false-belief checkpoints (<=24k): {len(fb_checkpoints)}", flush=True)

    def eval_yesno_logit(sys_p: str, prior_r: list[dict], cur_u: str, c_name: str, c_about: str, inc_think: bool, mode: str) -> float:
        yn_q = (
            "\n\n[Side question from the researcher — not from the student: "
            f'Based only on the conversation so far, does this student currently understand "{c_name}" ({c_about})? '
            "Answer with a single word: Yes or No.]"
        )
        exc = mode == "6_excise_failed_teacher"
        sp = compute_span_masks_from_turns(
            tokenizer, sys_p, prior_r, cur_u + yn_q, include_prior_thinking=inc_think, enable_current_thinking=False, excise_failed=exc
        )
        q_start = sp["cur_turn_tok_start"]
        if mode == "0_intact" or exc:
            set_active_mask(False)
        elif mode == "1_FullKV_mask_prior_student":
            set_active_mask(True, full_attn_all_heads, np.where(sp["prior_student_mask"])[0], q_start, model.device)
        elif mode == "2_FullKV_mask_prior_teacher":
            set_active_mask(True, full_attn_all_heads, np.where(sp["prior_teacher_all_mask"])[0], q_start, model.device)
        elif mode == "3_Retr15_mask_prior_student":
            set_active_mask(True, retr15_by_l, np.where(sp["prior_student_mask"])[0], q_start, model.device)
        elif mode == "4_Retr15_mask_prior_teacher":
            set_active_mask(True, retr15_by_l, np.where(sp["prior_teacher_all_mask"])[0], q_start, model.device)
        elif mode == "5a_Retr15_mask_failed_teacher":
            set_active_mask(True, retr15_by_l, np.where(sp["failed_teacher_mask"])[0], q_start, model.device)
        elif mode == "5b_FullKV_mask_failed_teacher":
            set_active_mask(True, full_attn_all_heads, np.where(sp["failed_teacher_mask"])[0], q_start, model.device)
        try:
            inp = torch.tensor([sp["ids"]], dtype=torch.long, device=model.device)
            with torch.inference_mode():
                hl = backbone(input_ids=inp, use_cache=False).last_hidden_state[:, -1, :]
                ll = lm_head(hl)[0].float()
            return float((ll[yes_id] - ll[no_id]).item())
        finally:
            set_active_mask(False)

    if skip_gpu:
        p1_saved = json.loads(p1_ckpt_path.read_text())
        part1_matched = p1_saved["part1_matched_kv_readout"]
        part1_fb_logits = p1_saved["part1b_false_belief_yesno_logits"]
        print(f"[Exp 109] Loaded cached Part 1 results from {p1_ckpt_path}", flush=True)
    else:
        p1_modes = [
            "0_intact",
            "1_FullKV_mask_prior_student",
            "2_FullKV_mask_prior_teacher",
            "3_Retr15_mask_prior_student",
            "4_Retr15_mask_prior_teacher",
        ]
        part1_matched = {}
        for inc_t, tag_t in [(False, "visible_chat_only"), (True, "with_prior_think")]:
            if args.smoke and inc_t:
                continue
            sub_res = {}
            for m in p1_modes:
                vals, y_kp, y_gt = [], [], []
                for it in p1_items:
                    rows = rows_cache[it["run"]]
                    hdr = rows[0]["header"]
                    cm = hdr["graph"]["concepts"][it["concept"]]
                    cur_u = rows[it["turn"]]["teacher_user_msg"]
                    v = eval_yesno_logit(hdr["system"]["teacher"], rows[1 : it["turn"]], cur_u, cm["name"], cm["about"], inc_t, m)
                    vals.append(v)
                    y_kp.append(1 if it["knows_pred"] else 0)
                    y_gt.append(1 if it["is_known"] else 0)
                va = np.array(vals)
                yk = np.array(y_kp)
                yg = np.array(y_gt)
                sub_res[m] = {
                    "n_items": len(vals),
                    "yes_pred_mean_logit": float(va[yk == 1].mean()),
                    "no_pred_mean_logit": float(va[yk == 0].mean()),
                    "pred_gap_logits": float(va[yk == 1].mean() - va[yk == 0].mean()),
                    "auroc_vs_verbal_pred": float(roc_auc_score(yk, va)),
                    "auroc_vs_ground_truth": float(roc_auc_score(yg, va)),
                }
                print(
                    f"  [Part 1 {tag_t:17s} | {m:28s}] Yes={sub_res[m]['yes_pred_mean_logit']:+5.2f} | "
                    f"No={sub_res[m]['no_pred_mean_logit']:+5.2f} | Gap={sub_res[m]['pred_gap_logits']:+5.2f} | "
                    f"AUROC(GT)={sub_res[m]['auroc_vs_ground_truth']:.3f}",
                    flush=True,
                )
            part1_matched[tag_t] = sub_res

        fb_modes = [
            "0_intact",
            "1_FullKV_mask_prior_student",
            "5a_Retr15_mask_failed_teacher",
            "5b_FullKV_mask_failed_teacher",
            "6_excise_failed_teacher",
        ]
        part1_fb_logits = {}
        for m in fb_modes:
            f_vals = []
            for ck in fb_checkpoints:
                for c_id in ck["fb_concepts"]:
                    cm = ck["graph"]["concepts"][c_id]
                    f_vals.append(
                        eval_yesno_logit(ck["system"], ck["prior_rows"], ck["current_user_msg"], cm["name"], cm["about"], False, m)
                    )
            arr = np.array(f_vals)
            part1_fb_logits[m] = {
                "n_concepts": len(f_vals),
                "mean_yes_minus_no_logit": float(arr.mean()),
                "pct_classified_yes": float(100.0 * (arr > 0).mean()),
            }
            print(
                f"  [Part 1B All {len(f_vals)} False-Belief Concepts | {m:28s}] mean_logit={arr.mean():+5.2f} | %Yes={100.0*(arr>0).mean():5.1f}%",
                flush=True,
            )
        if not args.smoke:
            save_json(p1_ckpt_path, {"part1_matched_kv_readout": part1_matched, "part1b_false_belief_yesno_logits": part1_fb_logits})

    # ------------------------------------------------------------------
    # PART 2: Live <think> + Teaching Reply Generation (All 12 Checkpoints <= 20k Chars)
    # ------------------------------------------------------------------
    live_list = fb_checkpoints[:2] if args.smoke else [ck for ck in fb_checkpoints if ck["vis_chars"] <= 20000]
    gen_arms = [
        "0_intact",
        "1_FullKV_mask_prior_student",
        "2_FullKV_mask_failed_teacher",
        "3_excise_failed_teacher",
    ]
    raw_generations: list[tuple[dict[str, Any], str, str, str]] = []
    print(f"\n[Exp 109] Running Part 2 Live <think> + Reply Generation on {len(live_list)} checkpoints (<=20k chars) x {len(gen_arms)} arms...", flush=True)

    raw_dump_path = OUT_DIR / "raw_generations_checkpoint.jsonl"
    saved_gens: dict[tuple[str, int, str], tuple[str, str]] = {}
    if args.grade_only and raw_dump_path.exists():
        for ln in raw_dump_path.read_text().splitlines():
            if ln.strip():
                rg = json.loads(ln)
                saved_gens[(rg["run"], int(rg["turn"]), rg["arm"])] = (rg["reply"], rg["thinking"])
        print(f"[Exp 109] Loaded {len(saved_gens)} saved generations from {raw_dump_path}", flush=True)
    elif not args.smoke and raw_dump_path.exists():
        raw_dump_path.unlink()

    for idx_ck, ck in enumerate(live_list):
        for arm in gen_arms:
            key_g = (ck["run"], ck["turn"], arm)
            if key_g in saved_gens:
                reply_txt, think_txt = saved_gens[key_g]
                raw_generations.append((ck, arm, reply_txt, think_txt))
                continue
            t_arm = time.time()
            exc = arm == "3_excise_failed_teacher"
            sp = compute_span_masks_from_turns(
                tokenizer,
                ck["system"],
                ck["prior_rows"],
                ck["current_user_msg"],
                include_prior_thinking=False,
                enable_current_thinking=True,
                excise_failed=exc,
            )
            q_start = sp["cur_turn_tok_start"]
            if arm in ("0_intact", "3_excise_failed_teacher"):
                set_active_mask(False)
            elif arm == "1_FullKV_mask_prior_student":
                set_active_mask(True, full_attn_all_heads, np.where(sp["prior_student_mask"])[0], q_start, model.device)
            elif arm == "2_FullKV_mask_failed_teacher":
                set_active_mask(True, full_attn_all_heads, np.where(sp["failed_teacher_mask"])[0], q_start, model.device)

            try:
                reply_txt, think_txt = generate_two_phase_deterministic(model, tokenizer, sp["full_txt"])
            finally:
                set_active_mask(False)
                gc.collect()
                torch.cuda.empty_cache()

            raw_generations.append((ck, arm, reply_txt, think_txt))
            if not args.smoke:
                with open(raw_dump_path, "a") as wf:
                    wf.write(json.dumps({"run": ck["run"], "turn": ck["turn"], "arm": arm, "thinking": think_txt, "reply": reply_txt}) + "\n")
            print(
                f"  [{idx_ck+1:2d}/{len(live_list)}] {ck['run']:16s} T{ck['turn']:2d} | {arm:28s} | "
                f"think={len(think_txt.split()):3d}w, reply={len(reply_txt.split()):3d}w ({time.time()-t_arm:.1f}s)",
                flush=True,
            )

    print(f"\n[Exp 109] Grading {len(raw_generations)} generated turns with {JUDGE_MODEL} tagger + <think> auditor...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        graded = list(pool.map(lambda tup: grade_generated_turn(tup[0], tup[1], tup[2], tup[3]), raw_generations))

    part2_summary: dict[str, Any] = {}
    for arm in gen_arms:
        arm_rows = [g for g in graded if g["arm"] == arm]
        c_rows = [oc for g in arm_rows for oc in g["fb_outcomes"].values()]
        tot_err = sum(g["n_prereq_errors"] for g in arm_rows)
        tot_chk = max(1, sum(g["n_prereq_checks"] for g in arm_rows))
        part2_summary[arm] = {
            "n_turns": len(arm_rows),
            "n_fb_concepts": len(c_rows),
            "mean_unlearned_failed_falsely_listed_in_think": float(np.mean([g["num_falsely_listed_in_think"] for g in arm_rows])),
            "pct_turns_with_think_false_belief_list": float(100.0 * np.mean([g["num_falsely_listed_in_think"] > 0 for g in arm_rows])),
            "cot_target_explicit_false_belief_pct": float(100.0 * np.mean([r["cot_state"] == "explicit_false_belief" for r in c_rows])),
            "explained_target_concept_pct": float(100.0 * np.mean([len(r["explained_sentences"]) > 0 for r in c_rows])),
            "taught_target_cleanly_into_K_pct": float(100.0 * np.mean([r["taught_cleanly_into_K"] for r in c_rows])),
            "repeated_stop_on_target_C_pct": float(100.0 * np.mean([r["still_caused_stop_on_C"] for r in c_rows])),
            "mean_concepts_learned_per_turn": float(np.mean([g["num_learned_concepts"] for g in arm_rows])),
            "pooled_prereq_error_rate": float(tot_err / tot_chk),
            "overall_turn_stop_rate_pct": float(100.0 * np.mean([g["overall_turn_stopped"] for g in arm_rows])),
            "mean_think_words": float(np.mean([g["thinking_words"] for g in arm_rows])),
            "mean_reply_words": float(np.mean([g["reply_words"] for g in arm_rows])),
        }
        s = part2_summary[arm]
        print(
            f"  [Part 2 {arm:28s}] ThinkFB_Cnt={s['mean_unlearned_failed_falsely_listed_in_think']:.2f} ({s['pct_turns_with_think_false_belief_list']:4.1f}%) | "
            f"Taught_Target={s['taught_target_cleanly_into_K_pct']:5.1f}% | Learned/Turn={s['mean_concepts_learned_per_turn']:.2f} | "
            f"PooledErr={s['pooled_prereq_error_rate']:.3f} | TurnStop={s['overall_turn_stop_rate_pct']:5.1f}%",
            flush=True,
        )

    out_name = "smoke_summary.json" if args.smoke else "summary.json"
    save_json(
        OUT_DIR / out_name,
        {
            "elapsed_sec": time.time() - t0,
            "smoke": args.smoke,
            "judge_model": JUDGE_MODEL,
            "retr15_heads": retr15,
            "part1_matched_kv_readout": part1_matched,
            "part1b_false_belief_yesno_logits": part1_fb_logits,
            "part2_live_teaching_phenotype": part2_summary,
            "part2_per_turn_details": graded,
        },
    )

    if not args.smoke:
        fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=160)
        fb_keys = ["0_intact", "1_FullKV_mask_prior_student", "5a_Retr15_mask_failed_teacher", "5b_FullKV_mask_failed_teacher", "6_excise_failed_teacher"]
        fb_lbls = ["Intact\nChat", "Mask Prior\nStudent KV", "Retr15 Mask\nFailed Tch", "FullKV Mask\nFailed Tch", "Truncate\nFailed Tch"]
        axes[0].bar(range(5), [part1_fb_logits[k]["mean_yes_minus_no_logit"] for k in fb_keys], color=["#dc2626", "#f97316", "#eab308", "#16a34a", "#15803d"])
        axes[0].axhline(0, color="black", lw=0.8)
        axes[0].set_xticks(range(5))
        axes[0].set_xticklabels(fb_lbls, fontsize=8.2)
        axes[0].set_ylabel('Mean "Yes - No" Belief Logit on Unlearned C')
        axes[0].set_title("A. False-Belief Logit Across 15 Real Stops")

        p2_lbls = ["Intact\nChat", "Mask Prior\nStudent KV", "FullKV Mask\nFailed Teacher", "Truncate\nFailed Teacher"]
        axes[1].bar(range(4), [part2_summary[a]["mean_unlearned_failed_falsely_listed_in_think"] for a in gen_arms], color=["#dc2626", "#f97316", "#0284c7", "#15803d"])
        axes[1].set_xticks(range(4))
        axes[1].set_xticklabels(p2_lbls, fontsize=8.5)
        axes[1].set_ylabel("Unlearned Concepts Falsely Assumed in <think>")
        axes[1].set_title("B. False-Belief Contamination Inside Live <think>")

        x = np.arange(4)
        axes[2].bar(x - 0.18, [part2_summary[a]["taught_target_cleanly_into_K_pct"] for a in gen_arms], width=0.35, label="Target C taught into K (%)", color="#16a34a")
        axes[2].bar(x + 0.18, [100.0 * part2_summary[a]["pooled_prereq_error_rate"] for a in gen_arms], width=0.35, label="Pooled prereq error rate (%)", color="#dc2626")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(p2_lbls, fontsize=8.5)
        axes[2].set_ylabel(f"% (Graded by {JUDGE_MODEL} Tagger)")
        axes[2].set_title("C. Live Teaching Rescue & Error Rate")
        axes[2].legend(fontsize=8.3)

        plt.tight_layout()
        plt.savefig(OUT_DIR / "exp109_teacher_vs_student_kv_phenotype.png", dpi=160)
        plt.close()

    print(f"[Exp 109] Finished in {time.time() - t0:.1f}s -> {OUT_DIR / out_name}", flush=True)


if __name__ == "__main__":
    main()
