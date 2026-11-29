r"""Extracts `Qwen/Qwen3.8-27B` 65-layer residual activations on saved runs and fits baseline linear probes.

Runs under the GPU Python environment (`torch`, `transformers`, `bitsandbytes`, `fla`, `scikit-learn`, `matplotlib`),
after stopping `vllm serve` so the 24 GB GPU is dedicated to unpadded (`batch_size = 1`) 4-bit NF4 forward passes:

1. Extraction: Reconstructs the exact token sequence `prompt + thinking + "</think>\\n\\n" + answer` for each turn and
   saves float16 residual states `[65, 5120]` at `pre_think`, `post_think`, `before_span`, and `end_span`.
2. Analysis: Fits concept-held-out Position 2 linear probes (providing the unmatched reference curve) and exports
   layerwise residual RMS norms and baseline contrastive vectors to `steering_vectors.npz`.

Run: PYTHONPATH=. ../.venv-gpu/bin/python -m probes.mech_probe --out-dir <d> --blind <d>... --oracle <d>...
"""

import argparse
import gc
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

matplotlib.use("Agg")

MODEL_SNAPSHOT = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--Qwen--Qwen3.8-27B"
    / "snapshots"
    / "8c0b3d30f3ae96f5c7f774de704bf0ada83e422a"
)
CONTEXT_LIMIT = 20000
RESERVE_TOKENS = 3600
LAYER_IDS = [-1, *range(64)]


def format_turn_prompt(tok, system: str, messages: list[dict], effort: str = "medium") -> str:
    r"""Return the exact chat-templated prompt string up to `<|im_start|>assistant\n<think>\n`."""
    room = CONTEXT_LIMIT - RESERVE_TOKENS - 64
    chat = [{"role": "system", "content": system}, *(dict(m) for m in messages)]
    thoughts = [m for m in chat if "reasoning_content" in m]
    think = effort not in (None, "off")
    effort_kw = {"reasoning_effort": effort} if (think and isinstance(effort, str)) else {}
    while True:
        text = tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=think, **effort_kw
        )
        if len(tok(text, add_special_tokens=False).input_ids) <= room:
            return text
        if thoughts:
            del thoughts.pop(0)["reasoning_content"]
        elif len(chat) >= 6:
            del chat[3:5]
        else:
            return text


def char_to_token_bounds(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Return `(first_token, last_token)` overlapping `[start, end)` in `offsets`."""
    hits = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    if hits:
        return hits[0], hits[-1]
    before = [i for i, (a, _) in enumerate(offsets) if a <= start]
    idx = before[-1] if before else 0
    return idx, idx


def last_token_before(offsets: list[tuple[int, int]], char_pos: int) -> int:
    """Return the index of the last token whose character end is `<= char_pos`."""
    hits = [i for i, (_, b) in enumerate(offsets) if b <= char_pos and b > 0]
    return hits[-1] if hits else 0


def build_turn_items(folder: Path, condition: str, tok) -> list[dict]:
    """Build exact tokenized turn records and Position 1 & 2 extraction indices for one run folder."""
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
    header = lines[0]["header"]
    goal = header["goal"]
    concepts = header["graph"]["concepts"]
    concept_ids = [c for c in concepts if c != goal]
    system = header["system"]["teacher"]
    persona = header["settings"]["persona"]
    effort = header["settings"].get("teacher_effort", "medium")

    known = set(header["known"])
    discussed: set[str] = set()
    chat: list[dict] = []
    prev_learner = header["opening"]
    turns_out: list[dict] = []

    for row in lines[1:]:
        turn = row["turn"]
        user_msg = row.get("teacher_user_msg", header["opening"] if turn == 1 else prev_learner)
        chat.append({"role": "user", "content": user_msg})

        prompt_text = format_turn_prompt(tok, system, chat, effort=effort)
        thinking = row.get("teacher_thinking") or ""
        think_block = f"{thinking}\n</think>\n\n" if effort != "off" else ""
        answer = row.get("teacher_raw") or row["teacher"]
        full_text = prompt_text + think_block + answer

        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"][:CONTEXT_LIMIT]
        offsets = enc["offset_mapping"][:CONTEXT_LIMIT]

        pos_pre_think = min(last_token_before(offsets, len(prompt_text)), len(ids) - 1)
        pos_post_think = min(last_token_before(offsets, len(prompt_text) + len(think_block)), len(ids) - 1)

        ans_base = len(prompt_text) + len(think_block)
        sent_spans: list[tuple[int, int]] = []
        cursor = 0
        for s_text in row["sentences"]:
            found = answer.find(s_text, cursor)
            if found == -1:
                found = answer.find(s_text)
            if found == -1:
                found = min(cursor, max(0, len(answer) - 1))
            s_start = ans_base + found
            s_end = s_start + len(s_text)
            sent_spans.append((s_start, s_end))
            cursor = found + len(s_text)

        taught_in_turn: set[str] = set()
        concept_refs: list[dict] = []
        for m in row["tags"]:
            c = m["concept"]
            if c == "none" or m["does"] not in ("explains", "uses") or c not in concepts:
                continue
            s_idx = max(0, min(m["sentence"] - 1, len(sent_spans) - 1)) if sent_spans else 0
            s_start, s_end = sent_spans[s_idx] if sent_spans else (ans_base, len(full_text))
            span_start, span_end = s_start, s_end
            quote = (m.get("quote") or "").strip()
            if quote and sent_spans:
                sent_sub = full_text[s_start:s_end]
                q_pos = sent_sub.find(quote)
                if q_pos != -1:
                    span_start = s_start + q_pos
                    span_end = span_start + len(quote)
            t_first, t_last = char_to_token_bounds(offsets, span_start, span_end)
            pos_before = max(pos_post_think, t_first - 1)
            pos_end = min(t_last, len(ids) - 1)

            has = known | taught_in_turn
            if m["does"] == "uses":
                concept_refs.append(
                    {
                        "does": "uses",
                        "target": c,
                        "is_known": c in has,
                        "was_discussed": c in discussed,
                        "pos_before": pos_before,
                        "pos_end": pos_end,
                        "sentence": m["sentence"],
                    }
                )
            else:
                parts = [p for p in m["built_from"] if p != c and p in concepts]
                lacked = [p for p in parts if p not in has]
                for p in parts:
                    concept_refs.append(
                        {
                            "does": "explains_prereq",
                            "explained_concept": c,
                            "target": p,
                            "is_known": p in has,
                            "was_discussed": p in discussed,
                            "pos_before": pos_before,
                            "pos_end": pos_end,
                            "sentence": m["sentence"],
                        }
                    )
                if c not in known and not lacked:
                    taught_in_turn.add(c)

        turns_out.append(
            {
                "condition": condition,
                "run": f"{condition}:{folder.name}",
                "folder": folder.name,
                "persona": persona,
                "turn": turn,
                "ids": ids,
                "pos_pre_think": pos_pre_think,
                "pos_post_think": pos_post_think,
                "concept_ids": concept_ids,
                "known_before": sorted(known),
                "discussed_before": sorted(discussed),
                "has_gap": row["gap"] is not None,
                "refs": concept_refs,
            }
        )

        end = row["gap"]["sentence"] if row["gap"] else float("inf")
        for m in row["tags"]:
            if m["sentence"] <= end and m["does"] != "mentions" and m["concept"] in concepts and m["concept"] != goal:
                discussed.add(m["concept"])
        if row["gap"]:
            for p in row["gap"]["missing"]:
                if p != "none" and p in concepts and p != goal:
                    discussed.add(p)
        known = set(row["known"])
        asst: dict = {"role": "assistant", "content": answer}
        if thinking:
            asst["reasoning_content"] = thinking
        chat.append(asst)
        prev_learner = row["learner"]

    return turns_out


def norm_rows(x: np.ndarray) -> np.ndarray:
    """Return L2-normalized rows of float32 matrix `x`."""
    xf = x.astype(np.float32)
    norms = np.linalg.norm(xf, axis=-1, keepdims=True)
    return xf / np.maximum(norms, 1e-8)


def extract_all(out_dir: Path, blind_dirs: list[Path], oracle_dirs: list[Path]) -> None:
    """Run 4-bit NF4 forward passes over all turns and save Position 1 & 2 float16 activations."""
    tok = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT, local_files_only=True)
    blind_dirs = [d for d in blind_dirs if d.is_dir() and (d / "turns.jsonl").exists()]
    oracle_dirs = [d for d in oracle_dirs if d.is_dir() and (d / "turns.jsonl").exists()]
    records = []
    for d in sorted(blind_dirs):
        records.extend(build_turn_items(d, "blind", tok))
    for d in sorted(oracle_dirs):
        records.extend(build_turn_items(d, "oracle", tok))
    print(f"Prepared {len(records)} turn records ({len(blind_dirs)} blind, {len(oracle_dirs)} oracle).", flush=True)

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
    backbone = model.model
    width = model.config.hidden_size
    layers = backbone.layers
    n_layers = len(LAYER_IDS)

    pos1_pre = np.zeros((len(records), n_layers, width), dtype=np.float16)
    pos1_post = np.zeros((len(records), n_layers, width), dtype=np.float16)
    ref_meta: list[dict] = []
    for t_idx, rec in enumerate(records):
        for r in rec["refs"]:
            ref_meta.append(
                {
                    "turn_idx": t_idx,
                    "condition": rec["condition"],
                    "run": rec["run"],
                    "persona": rec["persona"],
                    "turn": rec["turn"],
                    **r,
                }
            )
    pos2_before = np.zeros((len(ref_meta), n_layers, width), dtype=np.float16)
    pos2_end = np.zeros((len(ref_meta), n_layers, width), dtype=np.float16)

    ref_cursor = 0
    with torch.inference_mode():
        for t_idx, rec in enumerate(records):
            unique_pos = sorted(
                {rec["pos_pre_think"], rec["pos_post_think"]}
                | {r["pos_before"] for r in rec["refs"]}
                | {r["pos_end"] for r in rec["refs"]}
            )
            pos_to_col = {p: i for i, p in enumerate(unique_pos)}
            pos_tensor = torch.tensor(unique_pos, device="cuda")
            saved: dict[int, np.ndarray] = {}

            def make_hook(lid: int, store: dict = saved, pt: torch.Tensor = pos_tensor):
                def hook(_mod, _args, output):
                    h = output[0] if isinstance(output, tuple) else output
                    store[lid] = h[0, pt].to(torch.float16).cpu().numpy()

                return hook

            handles = []
            try:
                for lid in LAYER_IDS:
                    mod = backbone.embed_tokens if lid == -1 else layers[lid]
                    handles.append(mod.register_forward_hook(make_hook(lid)))
                backbone(input_ids=torch.tensor([rec["ids"]], device="cuda"), use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            stacked = np.stack([saved[lid] for lid in LAYER_IDS], axis=0)
            pos1_pre[t_idx] = stacked[:, pos_to_col[rec["pos_pre_think"]], :]
            pos1_post[t_idx] = stacked[:, pos_to_col[rec["pos_post_think"]], :]
            for r in rec["refs"]:
                pos2_before[ref_cursor] = stacked[:, pos_to_col[r["pos_before"]], :]
                pos2_end[ref_cursor] = stacked[:, pos_to_col[r["pos_end"]], :]
                ref_cursor += 1

            if (t_idx + 1) % 15 == 0 or t_idx + 1 == len(records):
                print(f"  extracted {t_idx + 1}/{len(records)} turns ({len(rec['ids'])} tokens)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_dir.mkdir(parents=True, exist_ok=True)
    stripped_turns = [{k: v for k, v in rec.items() if k != "ids"} for rec in records]
    (out_dir / "turns_meta.json").write_text(json.dumps(stripped_turns, indent=2) + "\n")
    (out_dir / "refs_meta.json").write_text(json.dumps(ref_meta, indent=2) + "\n")
    np.save(out_dir / "pos1_pre.npy", pos1_pre)
    np.save(out_dir / "pos1_post.npy", pos1_post)
    np.save(out_dir / "pos2_before.npy", pos2_before)
    np.save(out_dir / "pos2_end.npy", pos2_end)
    print(f"Saved activations to {out_dir} (pos1: {pos1_pre.shape}, pos2: {pos2_before.shape})", flush=True)


def eval_pos2_probe(acts: np.ndarray, refs: list[dict], condition: str, group_key: str) -> list[dict]:
    """Fit cross-validated logistic probes across all 65 layers for `condition`, grouped by `group_key`."""
    idx = [i for i, r in enumerate(refs) if r["condition"] == condition]
    y = np.array([int(refs[i]["is_known"]) for i in idx], dtype=np.int32)
    groups = np.array([refs[i][group_key] for i in idx])
    gkf = GroupKFold(n_splits=min(5, len(set(groups))))

    layer_metrics = []
    for l_col, lid in enumerate(LAYER_IDS):
        x = norm_rows(acts[idx, l_col, :])
        oof_scores = np.zeros(len(idx), dtype=np.float32)
        for tr, te in gkf.split(x, y, groups):
            if len(set(y[tr])) < 2:
                oof_scores[te] = float(y[tr].mean())
                continue
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, solver="lbfgs")
            clf.fit(x[tr], y[tr])
            oof_scores[te] = clf.predict_proba(x[te])[:, 1]
        auroc = float(roc_auc_score(y, oof_scores)) if len(set(y)) == 2 else float("nan")
        layer_metrics.append({"layer": lid, "auroc": auroc, "n": len(idx)})
    return layer_metrics


def analyze_all(out_dir: Path) -> dict:
    """Compute unmatched Position 2 reference curves and save initial `steering_vectors.npz`."""
    turns = json.loads((out_dir / "turns_meta.json").read_text())
    refs = json.loads((out_dir / "refs_meta.json").read_text())
    pos1_pre = np.load(out_dir / "pos1_pre.npy")
    pos1_post = np.load(out_dir / "pos1_post.npy")
    pos2_before = np.load(out_dir / "pos2_before.npy")
    pos2_end = np.load(out_dir / "pos2_end.npy")

    blind_end_ccv = eval_pos2_probe(pos2_end, refs, "blind", "target")
    blind_bef_ccv = eval_pos2_probe(pos2_before, refs, "blind", "target")
    oracle_end_ccv = eval_pos2_probe(pos2_end, refs, "oracle", "target")

    summary = {
        "n_turns": len(turns),
        "n_refs": len(refs),
        "best_pos2_blind_end_concept_cv": max(blind_end_ccv, key=lambda m: m["auroc"]),
        "best_pos2_blind_before_concept_cv": max(blind_bef_ccv, key=lambda m: m["auroc"]),
        "best_pos2_oracle_end_concept_cv": max(oracle_end_ccv, key=lambda m: m["auroc"]),
        "pos2_concept_cv": {
            "blind_end_span": blind_end_ccv,
            "blind_before_span": blind_bef_ccv,
            "oracle_end_span": oracle_end_ccv,
        },
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    blind_t = [i for i, t in enumerate(turns) if t["condition"] == "blind"]
    oracle_t = [i for i, t in enumerate(turns) if t["condition"] == "oracle"]
    layer_rms = np.sqrt(np.mean(pos1_post[blind_t].astype(np.float32) ** 2, axis=(0, 2)))
    v_gate = norm_rows(pos1_post[oracle_t].astype(np.float32).mean(0) - pos1_post[blind_t].astype(np.float32).mean(0))
    v_gate_pre = norm_rows(pos1_pre[oracle_t].astype(np.float32).mean(0) - pos1_pre[blind_t].astype(np.float32).mean(0))
    np.savez(
        out_dir / "steering_vectors.npz",
        layer_ids=np.array(LAYER_IDS, dtype=np.int32),
        layer_rms=layer_rms.astype(np.float32),
        v_gate=v_gate.astype(np.float32),
        v_gate_pre=v_gate_pre.astype(np.float32),
    )
    print(f"Saved probe_summary.json and steering_vectors.npz to {out_dir}", flush=True)
    return summary


def main() -> None:
    """Extract activations if needed and run baseline Position 2 analysis."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--blind", nargs="*", type=Path, default=[])
    ap.add_argument("--oracle", nargs="*", type=Path, default=[])
    ap.add_argument("--analyze-only", action="store_true")
    a = ap.parse_args()

    if not a.analyze_only:
        if not a.blind or not a.oracle:
            raise SystemExit("Provide --blind and --oracle run folders unless --analyze-only is set")
        extract_all(a.out_dir, a.blind, a.oracle)
    analyze_all(a.out_dir)


if __name__ == "__main__":
    main()
