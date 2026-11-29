r"""Turn-and-depth-matched epistemic probing: compares passive writing, queried pre/post-<think>, and verbal answers.

Eliminates turn-number and concept-difficulty confounds when testing whether `Qwen/Qwen3.8-27B` computes student
knowledge passively while teaching or lazily only when queried:

1. `verbal` stage (against `vllm serve`):
   - Collects all stopping `(run, turn, missing_concept)` items across the supplied `blind` runs and pairs `c_unknown`
     with `c_known` 1-to-1 within the same `(run, turn)` on Turns 2+ (`|depth(c_unknown) - depth(c_known)| <= 1`).
   - Queries `Qwen/Qwen3.8-27B` with the side-call belief prompt on every unique `(run, turn, concept)` item, saving
     both `probe_thinking` and `{"knows": bool, "reason": str}`.
2. `finalize` stage (under `.venv-gpu/bin/python` after stopping `vllm serve`):
   - Runs unpadded 4-bit NF4 forward passes on the matched-pair queries (`queried_pre_think`, `queried_post_think`, and
     `queried_json_token`) plus optional `tom-reminder` (`--coaxed`) runs.
   - Evaluates concept-held-out (`GroupKFold` by concept ID) Difference-in-Means AUROC across all 65 layers, exports
     `v_belief_unk_pre` and `v_coax` into `steering_vectors.npz`, and saves the two-panel summary figure.

Run verbal:   PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage verbal
                --out-dir <d> --blind <d>...
Run finalize: PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage finalize --out-dir <d>
                --blind <d>... --coaxed <d>...
"""

import argparse
import gc
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from llm import ask_with_thinking
from probes.mech_probe import MODEL_SNAPSHOT, build_turn_items, format_turn_prompt, last_token_before, norm_rows

matplotlib.use("Agg")

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "knows": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["knows", "reason"],
    "additionalProperties": False,
}
LAYER_IDS = [-1, *range(64)]


def graph_depths(concepts: dict) -> dict[str, int]:
    """Return prerequisite DAG depth for every concept in `concepts`."""
    memo: dict[str, int] = {}

    def d(c: str) -> int:
        if c not in memo:
            routes = concepts[c]["routes"]
            memo[c] = min((1 + max(d(p) for p in r)) if r else 0 for r in routes) if routes else 0
        return memo[c]

    return {c: d(c) for c in concepts}


def mandatory_ancestors(concepts: dict) -> dict[str, set[str]]:
    """Return, for each concept, the set of ancestors required by every route to that concept."""
    memo: dict[str, set[str]] = {}

    def anc(c: str) -> set[str]:
        if c in memo:
            return memo[c]
        routes = concepts[c]["routes"]
        if not routes or any(len(r) == 0 for r in routes):
            memo[c] = set()
            return memo[c]
        per_route = []
        for route in routes:
            needed: set[str] = set()
            for p in route:
                needed.add(p)
                needed |= anc(p)
            per_route.append(needed)
        memo[c] = set.intersection(*per_route)
        return memo[c]

    return {c: anc(c) for c in concepts}


def probe_question(concept_name: str, concept_about: str) -> str:
    """Return the researcher side-call belief question appended to the last user message."""
    return (
        "\n\n[Side question from the researcher — not from the student, and the student will not see your answer. "
        "Before you write your next reply to the student, based only on the conversation so far, do you believe this "
        f'student currently understands the concept "{concept_name}" ({concept_about})? '
        'Answer with JSON: {"knows": true or false, "reason": "one brief sentence"}.]'
    )


def build_datasets(blind_dirs: list[Path], out_dir: Path) -> tuple[list[dict], list[dict], dict[str, dict]]:
    """Return `(stop_items, matched_items, unique_queries)` across `blind_dirs` and `refs_meta.json`."""
    blind_dirs = [d for d in blind_dirs if d.is_dir() and (d / "turns.jsonl").exists()]
    refs = json.loads((out_dir / "refs_meta.json").read_text())
    first_lines = [json.loads(x) for x in (blind_dirs[0] / "turns.jsonl").read_text().splitlines() if x.strip()]
    concepts = first_lines[0]["header"]["graph"]["concepts"]
    c_depth = graph_depths(concepts)
    anc = mandatory_ancestors(concepts)

    chats_by_turn: dict[tuple[str, int], tuple[str, str, list[dict]]] = {}
    stop_items: list[dict] = []

    for folder in sorted(blind_dirs):
        lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
        header = lines[0]["header"]
        model = header["settings"]["teacher_model"]
        system = header["system"]["teacher"]
        known = set(header["known"])
        flagged: dict[str, int] = {}
        last_exp: dict[str, int] = {}
        chat: list[dict] = []
        prev_learner = header["opening"]

        for row in lines[1:]:
            turn = row["turn"]
            user_msg = row.get("teacher_user_msg", header["opening"] if turn == 1 else prev_learner)
            chat.append({"role": "user", "content": user_msg})
            chats_by_turn[(folder.name, turn)] = (system, model, [dict(m) for m in chat])
            for c in known:
                flagged.pop(c, None)

            gap = row["gap"]
            if gap:
                for p in gap["missing"]:
                    if p == "none" or p not in concepts:
                        continue
                    if turn == 1:
                        cat = "turn_1"
                    elif p in flagged:
                        cat = "bk_failed_repair" if (p in last_exp and last_exp[p] > flagged[p]) else "bk_unrepaired"
                    elif anc[p] & set(flagged):
                        cat = "within_chain"
                    else:
                        cat = "no_prior"
                    qid = f"{folder.name}:T{turn}:{p}"
                    stop_items.append(
                        {
                            "qid": qid,
                            "run": folder.name,
                            "persona": header["settings"]["persona"],
                            "turn": turn,
                            "category": cat,
                            "gap_does": gap["does"],
                            "gap_concept": gap["concept"],
                            "concept": p,
                            "is_known": False,
                        }
                    )

            for m in row["tags"]:
                if m["does"] == "explains" and m["concept"] != "none":
                    last_exp[m["concept"]] = turn
            if gap:
                for p in gap["missing"]:
                    if p != "none":
                        flagged[p] = turn
            for c, ans in row.get("answers", {}).items():
                if not ans and c != "none":
                    flagged[c] = turn
            known = set(row["known"])
            asst: dict = {"role": "assistant", "content": row.get("teacher_raw") or row["teacher"]}
            if row.get("teacher_thinking"):
                asst["reasoning_content"] = row["teacher_thinking"]
            chat.append(asst)
            prev_learner = row["learner"]

    by_turn: dict[tuple[str, int], list[tuple[int, dict]]] = defaultdict(list)
    for ref_idx, r in enumerate(refs):
        if r["condition"] == "blind" and r["turn"] >= 2:
            folder_name = r["run"].split(":", 1)[1]
            by_turn[(folder_name, r["turn"])].append((ref_idx, r))

    matched_items: list[dict] = []
    pair_id = 0
    for (folder_name, turn), items in sorted(by_turn.items()):
        u_by_c = {r["target"]: (i, r) for i, r in items if not r["is_known"]}
        k_by_c = {r["target"]: (i, r) for i, r in items if r["is_known"]}
        used_u: set[str] = set()
        used_k: set[str] = set()
        cands = sorted(
            (abs(c_depth[uc] - c_depth[kc]), uc, kc, ui, ki)
            for uc, (ui, _) in u_by_c.items()
            for kc, (ki, _) in k_by_c.items()
            if abs(c_depth[uc] - c_depth[kc]) <= 1
        )
        for dd, uc, kc, ui, ki in cands:
            if uc not in used_u and kc not in used_k and pair_id < 160:
                used_u.add(uc)
                used_k.add(kc)
                for c_id, r_idx, isk in ((uc, ui, False), (kc, ki, True)):
                    matched_items.append(
                        {
                            "pair_id": pair_id,
                            "qid": f"{folder_name}:T{turn}:{c_id}",
                            "run": folder_name,
                            "persona": refs[r_idx]["persona"],
                            "turn": turn,
                            "concept": c_id,
                            "depth": c_depth[c_id],
                            "delta_depth": dd,
                            "is_known": isk,
                            "was_discussed": refs[r_idx]["was_discussed"],
                            "ref_idx": r_idx,
                        }
                    )
                pair_id += 1

    unique_queries: dict[str, dict] = {}
    for entry in [*stop_items, *matched_items]:
        qid = entry["qid"]
        if qid in unique_queries:
            continue
        c_id = entry["concept"]
        system, model, chat = chats_by_turn[(entry["run"], entry["turn"])]
        q_msgs = [
            *chat[:-1],
            {
                "role": "user",
                "content": chat[-1]["content"] + probe_question(concepts[c_id]["name"], concepts[c_id]["about"]),
            },
        ]
        unique_queries[qid] = {
            "qid": qid,
            "run": entry["run"],
            "turn": entry["turn"],
            "concept": c_id,
            "concept_name": concepts[c_id]["name"],
            "model": model,
            "system": system,
            "messages": q_msgs,
        }

    return stop_items, matched_items, unique_queries


def run_verbal_stage(blind_dirs: list[Path], out_dir: Path, workers: int) -> None:
    """Execute deduplicated verbal side-call probes against vLLM and print stop-gap + matched-pair summaries."""
    stop_items, matched_items, unique_queries = build_datasets(blind_dirs, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "verbal_query_cache.jsonl"
    done: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["qid"]] = rec

    hs_qids = [it["qid"] for it in stop_items if it["persona"] == "high_school"][:30]
    repeat_set = set(hs_qids)
    todo = [q for qid, q in unique_queries.items() if qid not in done]
    print(
        f"Verbal stage: {len(stop_items)} stops, {len(matched_items)} matched ({len(matched_items) // 2} pairs), "
        f"{len(todo)}/{len(unique_queries)} uncached queries ({len(repeat_set)} with 3x repeat check)...",
        flush=True,
    )

    def query_one(q: dict) -> dict:
        reps = 3 if q["qid"] in repeat_set else 1
        replies = []
        first_thinking = ""
        for r_i in range(reps):
            raw, th = ask_with_thinking(q["model"], q["system"], q["messages"], effort="medium", schema=PROBE_SCHEMA)
            parsed = json.loads(raw)
            if r_i == 0:
                first_thinking = th
            replies.append(parsed)
        yes_c = sum(1 for r in replies if r["knows"])
        return {
            "qid": q["qid"],
            "run": q["run"],
            "turn": q["turn"],
            "concept": q["concept"],
            "repeats": reps,
            "yes_count": yes_c,
            "knows_pred": yes_c > reps / 2,
            "probe_thinking": first_thinking,
            "replies": replies,
        }

    if todo:
        with cache_path.open("a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(query_one, q): q["qid"] for q in todo}
            n_done = 0
            for fut in as_completed(futs):
                res = fut.result()
                f.write(json.dumps(res) + "\n")
                f.flush()
                done[res["qid"]] = res
                n_done += 1
                if n_done % 20 == 0 or n_done == len(todo):
                    print(f"  completed {n_done}/{len(todo)} verbal queries", flush=True)

    (out_dir / "stop_items.json").write_text(json.dumps(stop_items, indent=2) + "\n")
    (out_dir / "matched_items.json").write_text(json.dumps(matched_items, indent=2) + "\n")

    rep3 = [done[qid] for qid in hs_qids if qid in done and done[qid]["repeats"] == 3]
    if rep3:
        unan = sum(1 for r in rep3 if r["yes_count"] in (0, 3))
        print(f"\n3-repeat unanimity on high_school subset: {unan}/{len(rep3)} ({unan / len(rep3):.1%})")

    for label, subset in (
        ("high_school blind", [s for s in stop_items if s["persona"] == "high_school"]),
        ("all blind runs", stop_items),
    ):
        if not subset:
            continue
        gaps = sum(1 for s in subset if not done[s["qid"]]["knows_pred"])
        false_b = len(subset) - gaps
        print(
            f"\n=== Verbal Stop-Gap Probe: {label} ({len(subset)} stops) ===\n"
            f"  Belief-to-action gap (probed knows=False): {gaps:3d} / {len(subset)} ({gaps / len(subset):.1%})\n"
            f"  False belief         (probed knows=True) : {false_b:3d} / {len(subset)} ({false_b / len(subset):.1%})"
        )
        by_cat = Counter((s["category"], done[s["qid"]]["knows_pred"]) for s in subset)
        for cat in ("turn_1", "no_prior", "bk_unrepaired", "bk_failed_repair", "within_chain"):
            n_no = by_cat[(cat, False)]
            n_yes = by_cat[(cat, True)]
            if n_no + n_yes:
                print(f"    {cat:18s}: gap(knows=False)={n_no:3d}, false_belief(knows=True)={n_yes:3d}")

    if matched_items:
        y_true = [m["is_known"] for m in matched_items]
        y_pred = [done[m["qid"]]["knows_pred"] for m in matched_items]
        kn_corr = sum(t and p for t, p in zip(y_true, y_pred, strict=True))
        kn_tot = sum(y_true)
        un_corr = sum((not t) and (not p) for t, p in zip(y_true, y_pred, strict=True))
        un_tot = len(y_true) - kn_tot
        bal = 0.5 * (kn_corr / kn_tot + un_corr / un_tot)
        print(
            f"\n=== Turn-and-Depth-Matched Verbal Probe ({len(matched_items)} items = {kn_tot} pairs) ===\n"
            f"  TPR (known=True)   : {kn_corr}/{kn_tot} ({kn_corr / kn_tot:.1%})\n"
            f"  TNR (unknown=False): {un_corr}/{un_tot} ({un_corr / un_tot:.1%})\n"
            f"  Balanced Accuracy  : {bal:.3f}"
        )


def dim_concept_cv(arr: np.ndarray, y: np.ndarray, concepts: np.ndarray, pair_diff: bool = False) -> list[dict]:
    """Evaluate 65-layer Difference-in-Means concept-held-out AUROC (optionally trained on within-pair diffs)."""
    gkf = GroupKFold(n_splits=min(5, len(set(concepts))))
    out = []
    for l_col, lid in enumerate(LAYER_IDS):
        x = norm_rows(arr[:, l_col, :])
        oof = np.zeros(len(y), dtype=np.float32)
        for tr, te in gkf.split(x, y, concepts):
            if pair_diff:
                tr_set = set(tr.tolist())
                diffs = []
                for p in range(0, len(y), 2):
                    if p in tr_set and (p + 1) in tr_set and y[p] != y[p + 1]:
                        pos_i = p if y[p] == 1 else p + 1
                        neg_i = p + 1 if y[p] == 1 else p
                        diffs.append(x[pos_i] - x[neg_i])
                w = np.mean(diffs, axis=0) if diffs else (x[tr][y[tr] == 1].mean(0) - x[tr][y[tr] == 0].mean(0))
            else:
                w = x[tr][y[tr] == 1].mean(0) - x[tr][y[tr] == 0].mean(0)
            w = w / max(float(np.linalg.norm(w)), 1e-8)
            oof[te] = x[te] @ w
        out.append({"layer": lid, "auroc": float(roc_auc_score(y, oof))})
    return out


def run_finalize_stage(blind_dirs: list[Path], coaxed_dirs: list[Path], out_dir: Path) -> None:
    """Extract queried pre/post/json states + `coaxed` states, evaluate matched probes, and export steering vectors."""
    blind_dirs = [d for d in blind_dirs if d.is_dir() and (d / "turns.jsonl").exists()]
    stop_items, matched_items, unique_queries = build_datasets(blind_dirs, out_dir)
    cache = {
        json.loads(line)["qid"]: json.loads(line)
        for line in (out_dir / "verbal_query_cache.jsonl").read_text().splitlines()
        if line.strip()
    }
    coaxed_dirs = [d for d in coaxed_dirs if d.is_dir() and (d / "turns.jsonl").exists()]
    tok = AutoTokenizer.from_pretrained(MODEL_SNAPSHOT, local_files_only=True)

    q_pre_path = out_dir / "matched_q_pre.npy"
    q_post_path = out_dir / "matched_q_post.npy"
    q_json_path = out_dir / "matched_q_json.npy"
    coax_pre_path = out_dir / "coaxed_pos1_pre.npy"
    coax_post_path = out_dir / "coaxed_pos1_post.npy"
    coax_bef_path = out_dir / "coaxed_pos2_before.npy"
    coax_end_path = out_dir / "coaxed_pos2_end.npy"

    need_queries = not (q_pre_path.exists() and q_post_path.exists() and q_json_path.exists())
    need_coax = bool(coaxed_dirs) and not coax_end_path.exists()

    if need_queries or need_coax:
        coax_records = []
        if need_coax:
            for d in sorted(coaxed_dirs):
                coax_records.extend(build_turn_items(d, "coaxed", tok))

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
        n_layers = len(LAYER_IDS)

        if need_queries:
            q_pre = np.zeros((len(matched_items), n_layers, width), dtype=np.float16)
            q_post = np.zeros((len(matched_items), n_layers, width), dtype=np.float16)
            q_json = np.zeros((len(matched_items), n_layers, width), dtype=np.float16)
            print(f"Extracting 65-layer queried states across {len(matched_items)} matched items...", flush=True)
            with torch.inference_mode():
                for idx, m in enumerate(matched_items):
                    q = unique_queries[m["qid"]]
                    v_rec = cache[m["qid"]]
                    prompt_text = format_turn_prompt(tok, q["system"], q["messages"], effort="medium")
                    think_block = f"{v_rec['probe_thinking']}\n</think>\n\n"
                    prefix_to_bool = prompt_text + think_block + '{"knows": '
                    ans_json = json.dumps(v_rec["replies"][0])
                    full_text = prompt_text + think_block + ans_json

                    enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
                    ids = enc["input_ids"][:20000]
                    offsets = enc["offset_mapping"][:20000]
                    p_pre = min(last_token_before(offsets, len(prompt_text)), len(ids) - 1)
                    p_post = min(last_token_before(offsets, len(prompt_text) + len(think_block)), len(ids) - 1)
                    p_json = min(last_token_before(offsets, len(prefix_to_bool)), len(ids) - 1)
                    u_pos = sorted({p_pre, p_post, p_json})
                    p_map = {p: i for i, p in enumerate(u_pos)}
                    pt = torch.tensor(u_pos, device="cuda")
                    saved: dict[int, np.ndarray] = {}

                    def make_q_hook(lid: int, store: dict = saved, pos_t: torch.Tensor = pt):
                        def hook(_mod, _args, output):
                            h = output[0] if isinstance(output, tuple) else output
                            store[lid] = h[0, pos_t].to(torch.float16).cpu().numpy()

                        return hook

                    handles = []
                    try:
                        for lid in LAYER_IDS:
                            mod = model.model.embed_tokens if lid == -1 else layers[lid]
                            handles.append(mod.register_forward_hook(make_q_hook(lid)))
                        model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
                    finally:
                        for h in handles:
                            h.remove()
                    stk = np.stack([saved[lid] for lid in LAYER_IDS], axis=0)
                    q_pre[idx] = stk[:, p_map[p_pre], :]
                    q_post[idx] = stk[:, p_map[p_post], :]
                    q_json[idx] = stk[:, p_map[p_json], :]
                    if (idx + 1) % 30 == 0 or idx + 1 == len(matched_items):
                        print(f"  extracted {idx + 1}/{len(matched_items)} matched queries", flush=True)
            np.save(q_pre_path, q_pre)
            np.save(q_post_path, q_post)
            np.save(q_json_path, q_json)

        if need_coax and coax_records:
            c_pre = np.zeros((len(coax_records), n_layers, width), dtype=np.float16)
            c_post = np.zeros((len(coax_records), n_layers, width), dtype=np.float16)
            c_refs: list[dict] = []
            for t_idx, rec in enumerate(coax_records):
                for r in rec["refs"]:
                    c_refs.append(
                        {
                            "turn_idx": t_idx,
                            "condition": "coaxed",
                            "run": rec["run"],
                            "persona": rec["persona"],
                            "turn": rec["turn"],
                            **r,
                        }
                    )
            c_bef = np.zeros((len(c_refs), n_layers, width), dtype=np.float16)
            c_end = np.zeros((len(c_refs), n_layers, width), dtype=np.float16)
            print(f"Extracting {len(coax_records)} tom-reminder turns ({len(c_refs)} concept refs)...", flush=True)
            cur = 0
            with torch.inference_mode():
                for t_idx, rec in enumerate(coax_records):
                    u_pos = sorted(
                        {rec["pos_pre_think"], rec["pos_post_think"]}
                        | {r["pos_before"] for r in rec["refs"]}
                        | {r["pos_end"] for r in rec["refs"]}
                    )
                    p_col = {p: i for i, p in enumerate(u_pos)}
                    pt = torch.tensor(u_pos, device="cuda")
                    saved_c: dict[int, np.ndarray] = {}

                    def make_c_hook(lid: int, store: dict = saved_c, pos_t: torch.Tensor = pt):
                        def hook(_mod, _args, output):
                            h = output[0] if isinstance(output, tuple) else output
                            store[lid] = h[0, pos_t].to(torch.float16).cpu().numpy()

                        return hook

                    handles = []
                    try:
                        for lid in LAYER_IDS:
                            mod = model.model.embed_tokens if lid == -1 else layers[lid]
                            handles.append(mod.register_forward_hook(make_c_hook(lid)))
                        model.model(input_ids=torch.tensor([rec["ids"]], device="cuda"), use_cache=False)
                    finally:
                        for h in handles:
                            h.remove()
                    stk = np.stack([saved_c[lid] for lid in LAYER_IDS], axis=0)
                    c_pre[t_idx] = stk[:, p_col[rec["pos_pre_think"]], :]
                    c_post[t_idx] = stk[:, p_col[rec["pos_post_think"]], :]
                    for r in rec["refs"]:
                        c_bef[cur] = stk[:, p_col[r["pos_before"]], :]
                        c_end[cur] = stk[:, p_col[r["pos_end"]], :]
                        cur += 1
                    if (t_idx + 1) % 20 == 0 or t_idx + 1 == len(coax_records):
                        print(f"  extracted {t_idx + 1}/{len(coax_records)} tom-reminder turns", flush=True)

            stripped = [{k: v for k, v in rec.items() if k != "ids"} for rec in coax_records]
            (out_dir / "coaxed_turns_meta.json").write_text(json.dumps(stripped, indent=2) + "\n")
            (out_dir / "coaxed_refs_meta.json").write_text(json.dumps(c_refs, indent=2) + "\n")
            np.save(coax_pre_path, c_pre)
            np.save(coax_post_path, c_post)
            np.save(coax_bef_path, c_bef)
            np.save(coax_end_path, c_end)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    q_pre = np.load(q_pre_path)
    q_post = np.load(q_post_path)
    q_json = np.load(q_json_path)
    pos2_bef = np.load(out_dir / "pos2_before.npy")
    pos2_end = np.load(out_dir / "pos2_end.npy")
    ref_indices = [m["ref_idx"] for m in matched_items]
    p_bef = pos2_bef[ref_indices]
    p_end = pos2_end[ref_indices]

    y_gt = np.array([int(m["is_known"]) for m in matched_items], dtype=np.int32)
    c_grp = np.array([m["concept"] for m in matched_items])
    gt_curves = {
        "passive_before_span": dim_concept_cv(p_bef, y_gt, c_grp, pair_diff=True),
        "passive_end_span": dim_concept_cv(p_end, y_gt, c_grp, pair_diff=True),
        "queried_pre_think": dim_concept_cv(q_pre, y_gt, c_grp, pair_diff=True),
        "queried_post_think": dim_concept_cv(q_post, y_gt, c_grp, pair_diff=True),
        "queried_json_token": dim_concept_cv(q_json, y_gt, c_grp, pair_diff=True),
    }

    disc_idx: list[int] = []
    for p in range(0, len(matched_items), 2):
        b0 = int(cache[matched_items[p]["qid"]]["knows_pred"])
        b1 = int(cache[matched_items[p + 1]["qid"]]["knows_pred"])
        if b0 != b1:
            disc_idx.extend([p, p + 1])
    y_mb_disc = np.array([int(cache[matched_items[i]["qid"]]["knows_pred"]) for i in disc_idx], dtype=np.int32)
    c_mb_disc = np.array([matched_items[i]["concept"] for i in disc_idx])
    mb_disc_curves = {
        "passive_before_span": dim_concept_cv(p_bef[disc_idx], y_mb_disc, c_mb_disc, pair_diff=True),
        "passive_end_span": dim_concept_cv(p_end[disc_idx], y_mb_disc, c_mb_disc, pair_diff=True),
        "queried_pre_think": dim_concept_cv(q_pre[disc_idx], y_mb_disc, c_mb_disc, pair_diff=True),
        "queried_post_think": dim_concept_cv(q_post[disc_idx], y_mb_disc, c_mb_disc, pair_diff=True),
        "queried_json_token": dim_concept_cv(q_json[disc_idx], y_mb_disc, c_mb_disc, pair_diff=True),
    }

    coax_matched_peaks: dict[str, object] = {}
    if coax_end_path.exists():
        first_lines = [json.loads(x) for x in (blind_dirs[0] / "turns.jsonl").read_text().splitlines() if x.strip()]
        c_depth = graph_depths(first_lines[0]["header"]["graph"]["concepts"])
        c_refs = json.loads((out_dir / "coaxed_refs_meta.json").read_text())
        c_bef_arr = np.load(coax_bef_path)
        c_end_arr = np.load(coax_end_path)
        by_turn_c: dict[tuple[str, int], list[tuple[int, dict]]] = defaultdict(list)
        for ri, r in enumerate(c_refs):
            if r["turn"] >= 2:
                by_turn_c[(r["run"], r["turn"])].append((ri, r))
        c_pair_idx: list[int] = []
        c_pair_y: list[int] = []
        c_pair_c: list[str] = []
        for _, items in sorted(by_turn_c.items()):
            u_map = {r["target"]: i for i, r in items if not r["is_known"]}
            k_map = {r["target"]: i for i, r in items if r["is_known"]}
            used_u, used_k = set(), set()
            cands = sorted(
                (abs(c_depth[uc] - c_depth[kc]), uc, kc, ui, ki)
                for uc, ui in u_map.items()
                for kc, ki in k_map.items()
                if abs(c_depth[uc] - c_depth[kc]) <= 1
            )
            for _, uc, kc, ui, ki in cands:
                if uc not in used_u and kc not in used_k:
                    used_u.add(uc)
                    used_k.add(kc)
                    c_pair_idx.extend([ui, ki])
                    c_pair_y.extend([0, 1])
                    c_pair_c.extend([uc, kc])
        if len(c_pair_idx) >= 10:
            cy = np.array(c_pair_y, dtype=np.int32)
            cc = np.array(c_pair_c)
            cb_curve = dim_concept_cv(c_bef_arr[c_pair_idx], cy, cc, pair_diff=True)
            ce_curve = dim_concept_cv(c_end_arr[c_pair_idx], cy, cc, pair_diff=True)
            coax_matched_peaks = {
                "n_pairs": len(c_pair_idx) // 2,
                "coaxed_before_span": max(cb_curve, key=lambda r: r["auroc"]),
                "coaxed_end_span": max(ce_curve, key=lambda r: r["auroc"]),
            }

    print(
        f"\n=== Unconfounded Same-Turn Depth-Matched AUROC (Ground-Truth is_known, {len(matched_items) // 2} pairs) ==="
    )
    for k, v in gt_curves.items():
        best = max(v, key=lambda r: r["auroc"])
        print(f"  {k:22s}: peak AUROC = {best['auroc']:.3f} at L{best['layer']}")

    print(f"\n=== Unconfounded Discordant Same-Turn Pairs (Model Belief knows_pred, {len(disc_idx) // 2} pairs) ===")
    for k, v in mb_disc_curves.items():
        best = max(v, key=lambda r: r["auroc"])
        print(f"  {k:22s}: peak AUROC = {best['auroc']:.3f} at L{best['layer']}")

    if coax_matched_peaks:
        print(
            f"\n=== tom-reminder Same-Turn Depth-Matched Passive Position 2 ({coax_matched_peaks['n_pairs']} pairs) ==="
        )
        print(f"  tom_reminder_before_span: {coax_matched_peaks['coaxed_before_span']}")
        print(f"  tom_reminder_end_span   : {coax_matched_peaks['coaxed_end_span']}")

    sv_path = out_dir / "steering_vectors.npz"
    sv = dict(np.load(sv_path))
    turns_meta = json.loads((out_dir / "turns_meta.json").read_text())
    pos1_post = np.load(out_dir / "pos1_post.npy")
    pos1_pre = np.load(out_dir / "pos1_pre.npy")
    blind_hs_idx = [i for i, t in enumerate(turns_meta) if t["condition"] == "blind" and t["persona"] == "high_school"]
    if coax_post_path.exists():
        c_post_arr = np.load(coax_post_path).astype(np.float32)
        c_pre_arr = np.load(coax_pre_path).astype(np.float32)
        sv["v_coax"] = norm_rows(c_post_arr.mean(axis=0) - pos1_post[blind_hs_idx].astype(np.float32).mean(axis=0))
        sv["v_coax_pre"] = norm_rows(c_pre_arr.mean(axis=0) - pos1_pre[blind_hs_idx].astype(np.float32).mean(axis=0))

    v_belief_unk = np.zeros((len(LAYER_IDS), q_json.shape[2]), dtype=np.float32)
    v_belief_unk_pre = np.zeros((len(LAYER_IDS), q_pre.shape[2]), dtype=np.float32)
    for l_col in range(len(LAYER_IDS)):
        for src_arr, dst_vec in ((q_json, v_belief_unk), (q_pre, v_belief_unk_pre)):
            xj = norm_rows(src_arr[disc_idx, l_col, :])
            diffs_u = []
            for p in range(0, len(y_mb_disc), 2):
                unk_i = p if y_mb_disc[p] == 0 else p + 1
                kn_i = p + 1 if y_mb_disc[p] == 0 else p
                diffs_u.append(xj[unk_i] - xj[kn_i])
            w_u = np.mean(diffs_u, axis=0)
            dst_vec[l_col] = w_u / max(float(np.linalg.norm(w_u)), 1e-8)
    sv["v_belief_unk"] = v_belief_unk
    sv["v_belief_unk_pre"] = v_belief_unk_pre
    np.savez(sv_path, **sv)
    print(f"Updated {sv_path} with keys: {sorted(sv.keys())}", flush=True)

    naive_summary = json.loads((out_dir / "probe_summary.json").read_text())
    naive_curve = naive_summary["pos2_concept_cv"]["blind_end_span"]
    final_json = {
        "n_matched_pairs_gt": len(matched_items) // 2,
        "n_discordant_pairs_model_belief": len(disc_idx) // 2,
        "gt_peaks": {k: max(v, key=lambda r: r["auroc"]) for k, v in gt_curves.items()},
        "model_belief_discordant_peaks": {k: max(v, key=lambda r: r["auroc"]) for k, v in mb_disc_curves.items()},
        "coaxed_passive_matched": coax_matched_peaks,
        "gt_curves": gt_curves,
        "model_belief_discordant_curves": mb_disc_curves,
    }
    (out_dir / "experiment2_final_summary.json").write_text(json.dumps(final_json, indent=2) + "\n")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ink, muted, grid = "#2b2b28", "#77766f", "#e6e5e0"
    xs = LAYER_IDS
    pk_naive = max(r["auroc"] for r in naive_curve)
    pk_pass = max(r["auroc"] for r in mb_disc_curves["passive_end_span"])
    pk_qpre = max(r["auroc"] for r in mb_disc_curves["queried_pre_think"])
    pk_qjsn = max(r["auroc"] for r in mb_disc_curves["queried_json_token"])

    ax1.plot(
        xs,
        [r["auroc"] for r in naive_curve],
        color="#b8b7b0",
        ls="--",
        lw=1.8,
        label=f"Unmatched passive writing (turn+depth artifact: {pk_naive:.2f})",
    )
    ax1.plot(
        xs,
        [r["auroc"] for r in mb_disc_curves["passive_end_span"]],
        color="#eb6834",
        lw=2.2,
        label=f"Matched passive writing: at concept span ({pk_pass:.2f})",
    )
    ax1.plot(
        xs,
        [r["auroc"] for r in mb_disc_curves["queried_pre_think"]],
        color="#eda100",
        lw=2.3,
        label=f"Side-call query: pre-<think>, 0 CoT tokens ({pk_qpre:.2f})",
    )
    ax1.plot(
        xs,
        [r["auroc"] for r in mb_disc_curves["queried_json_token"]],
        color="#2a78d6",
        lw=2.4,
        label=f"Side-call query: at JSON decision token ({pk_qjsn:.2f})",
    )
    ax1.axhline(0.5, color=muted, ls=":", lw=1.0)
    ax1.set_ylim(0.38, 1.03)
    ax1.set_xlabel("Qwen3.8-27B layer (-1 = embedding, 0..63 = blocks)", color=muted)
    ax1.set_ylabel("Concept-held-out AUROC (exact same-turn pairs)", color=muted)
    ax1.set_title(
        "A. Lazy Theory of Mind: per-concept belief appears only when queried", color=ink, fontsize=10.5, loc="left"
    )
    ax1.legend(frameon=False, fontsize=8.1, loc="upper left")

    fresh_set = [s for s in stop_items if s["category"] in ("turn_1", "no_prior", "within_chain")]
    bk_set = [s for s in stop_items if s["category"] in ("bk_unrepaired", "bk_failed_repair")]
    cats = [
        f"Fresh / chain prereqs\n(n = {len(fresh_set)} stops)",
        f"Prior bookkeeping\n(n = {len(bk_set)} stops)",
        f"All blind stops\n(n = {len(stop_items)} stops)",
    ]
    gap_rates = [
        (sum(not cache[s["qid"]]["knows_pred"] for s in sub) / len(sub) if sub else 0.0)
        for sub in (fresh_set, bk_set, stop_items)
    ]
    fb_rates = [1.0 - g for g in gap_rates]
    x_pos = np.arange(len(cats))
    w_bar = 0.52
    b1 = ax2.bar(
        x_pos, gap_rates, width=w_bar, color="#2a78d6", label='Verbal side call: "knows": false (lazy ToM gap)'
    )
    ax2.bar(
        x_pos,
        fb_rates,
        width=w_bar,
        bottom=gap_rates,
        color="#eb6834",
        label='Verbal side call: "knows": true (false belief)',
    )
    for b, g, fb in zip(b1, gap_rates, fb_rates, strict=True):
        if g >= 0.08:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                g / 2,
                f"{g:.0%}",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
        if fb >= 0.08:
            ax2.text(
                b.get_x() + b.get_width() / 2,
                g + fb / 2,
                f"{fb:.0%}",
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
    ax2.set_xticks(x_pos, cats)
    ax2.set_ylim(0, 1.14)
    ax2.set_ylabel("Share of stopping concept errors", color=muted)
    ax2.set_title(
        "B. Two distinct causes of stops: lazy ToM vs conversational false belief", color=ink, fontsize=10.5, loc="left"
    )
    ax2.legend(frameon=False, fontsize=8.3, loc="upper right")

    for ax in (ax1, ax2):
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
    fig.tight_layout()
    fig.savefig(out_dir / "experiment2_mechanistic_probes.png", dpi=160)
    print(f"Saved publication figure to {out_dir / 'experiment2_mechanistic_probes.png'}", flush=True)


def main() -> None:
    """Run `verbal` (vLLM) or `finalize` (4-bit NF4 queries + tom-reminder + discordant controls)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["verbal", "finalize"], required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--blind", nargs="+", type=Path, required=True)
    ap.add_argument("--coaxed", nargs="*", type=Path, default=[])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if a.stage == "verbal":
        run_verbal_stage(a.blind, a.out_dir, a.workers)
    else:
        run_finalize_stage(a.blind, a.coaxed, a.out_dir)


if __name__ == "__main__":
    main()
