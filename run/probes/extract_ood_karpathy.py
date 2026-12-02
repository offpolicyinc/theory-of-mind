r"""Extracts an out-of-domain Karpathy Vector (`v_coax` / `v_karpathy`) from 10 non-ML subjects.

Two stages so the 24 GB GPU runs fast and cleanly without OOM:
1. `--stage generate` (via vLLM `RedHatAI/Qwen3.8-27B-INT4`): Generates Turn-1 `<think>` + reply for 60 diverse non-ML
   teaching questions under two chat-formatted prompts (no `#` Markdown headings): `blind` (`TEACHER`) and `tom_system`
   (`TEACHER + TEACHER_TOM`). Saves `ood_pairs.jsonl`.
2. `--stage extract` (via `.venv-gpu` 4-bit NF4 `Qwen/Qwen3.8-27B`): Runs unpadded `batch_size = 1` forward passes over
   the 120 saved turns, extracts 65-layer residual activations at `pos_pre_think` (`<think>\n`) and `pos_post_think`
   (`</think>\n\n`), computes `v_coax` and `v_coax_pre` plus `layer_rms`, and saves `steering_vectors.npz`.

Run:
  PYTHONPATH=. /home/peter-wang/.local/share/uv/tools/vllm/bin/python -m probes.extract_ood_karpathy \
      --stage generate --out-dir ../experiments/29-cross-domain-karpathy-vector
  PYTHONPATH=. ../.venv-gpu/bin/python -m probes.extract_ood_karpathy \
      --stage extract --out-dir ../experiments/29-cross-domain-karpathy-vector
"""

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np

OOD_QUESTIONS: list[tuple[str, str]] = [
    # 1. Molecular biology & genetics
    ("biology", "Can you explain how CRISPR-Cas9 edits a specific gene in DNA, step by step?"),
    ("biology", "Can you explain how a cell turns an mRNA strand into a folded protein, step by step?"),
    ("biology", "Can you explain how PCR amplifies a tiny sample of DNA into billions of copies, step by step?"),
    ("biology", "Can you explain how ATP synthase generates cellular energy inside mitochondria, step by step?"),
    ("biology", "Can you explain how epigenetic methylation changes gene expression without altering DNA sequence?"),
    ("biology", "Can you explain how the adaptive immune system remembers a pathogen for years?"),
    # 2. Physics & thermodynamics
    ("physics", "Can you explain how a Carnot heat engine sets the maximum possible efficiency, step by step?"),
    ("physics", "Can you explain how an MRI scanner turns nuclear spin into a 3D image of the body, step by step?"),
    ("physics", "Can you explain how a semiconductor p-n junction acts as a one-way valve for current, step by step?"),
    ("physics", "Can you explain how a laser produces coherent monochromatic light, step by step?"),
    ("physics", "Can you explain how superconductors carry electrical current with zero resistance?"),
    ("physics", "Can you explain why the Doppler effect shifts the pitch of an approaching siren?"),
    # 3. Economics & finance
    ("economics", "Can you explain how a central bank raising interest rates cools inflation, step by step?"),
    ("economics", "Can you explain why bond prices fall when market interest rates rise, step by step?"),
    (
        "economics",
        "Can you explain how comparative advantage makes trade mutually beneficial "
        "even when one country is better at everything?",
    ),
    ("economics", "Can you explain how a call option is priced from volatility and time to expiration?"),
    ("economics", "Can you explain how fractional-reserve banking expands the money supply?"),
    ("economics", "Can you explain why inflation expectations can become self-fulfilling?"),
    # 4. Medicine & physiology
    ("medicine", "Can you explain how a neuron fires an action potential along an axon, step by step?"),
    ("medicine", "Can you explain how a kidney nephron filters blood and concentrates urine, step by step?"),
    ("medicine", "Can you explain how an mRNA vaccine trains the body to fight a virus, step by step?"),
    ("medicine", "Can you explain how the blood clotting cascade stops a cut from bleeding?"),
    ("medicine", "Can you explain how insulin signaling lowers blood glucose after a meal?"),
    ("medicine", "Can you explain how bacteria evolve resistance to antibiotics?"),
    # 5. Chemistry
    (
        "chemistry",
        "Can you explain how a lithium-ion battery stores and releases energy "
        "during charging and discharging, step by step?",
    ),
    ("chemistry", "Can you explain how a catalyst speeds up a chemical reaction without being consumed?"),
    ("chemistry", "Can you explain how a pH buffer solution resists changes in acidity, step by step?"),
    ("chemistry", "Can you explain the difference between covalent, ionic, and hydrogen bonds?"),
    ("chemistry", "Can you explain how Le Chatelier's principle predicts shifts in chemical equilibrium?"),
    (
        "chemistry",
        "Can you explain why two mirror-image chiral molecules can have completely different biological effects?",
    ),
    # 6. Computer systems & networking
    ("systems", "Can you explain how a TLS handshake establishes an encrypted HTTPS connection, step by step?"),
    ("systems", "Can you explain how virtual memory and page tables isolate two running programs, step by step?"),
    ("systems", "Can you explain how a modern CPU uses branch prediction and pipelining to run faster?"),
    (
        "systems",
        "Can you explain how the Raft consensus algorithm keeps distributed servers in agreement, step by step?",
    ),
    ("systems", "Can you explain how DNS resolves a domain name into an IP address?"),
    ("systems", "Can you explain how a tracing garbage collector finds and frees unused memory?"),
    # 7. Earth science & astronomy
    (
        "astronomy",
        "Can you explain how GPS satellites need both special and general relativity to stay accurate, step by step?",
    ),
    ("astronomy", "Can you explain how nuclear fusion powers a star and why massive stars end in supernovae?"),
    ("astronomy", "Can you explain how the greenhouse effect warms Earth's surface, step by step?"),
    ("astronomy", "Can you explain how plate tectonics drives earthquakes and mountain formation?"),
    ("astronomy", "Can you explain how ocean thermohaline circulation moves heat around the globe?"),
    ("astronomy", "Can you explain how gravitational lensing bends light from distant galaxies?"),
    # 8. Engineering
    ("engineering", "Can you explain how a PID controller keeps a drone hovering steadily, step by step?"),
    ("engineering", "Can you explain how a turbofan jet engine generates thrust, step by step?"),
    ("engineering", "Can you explain why long-distance power grids use high-voltage AC rather than low-voltage DC?"),
    ("engineering", "Can you explain how error-correcting codes recover corrupted bits over a noisy channel?"),
    ("engineering", "Can you explain how total internal reflection keeps light trapped inside an optical fiber?"),
    (
        "engineering",
        "Can you explain how a suspension bridge distributes the weight of traffic into tension and compression?",
    ),
    # 9. Linguistics & cognitive science
    ("linguistics", "Can you explain how human listeners perceive continuous speech sounds as discrete phonemes?"),
    ("linguistics", "Can you explain the Chomsky hierarchy of formal grammars, step by step?"),
    ("linguistics", "Can you explain how working memory differs from long-term memory consolidation?"),
    ("linguistics", "Can you explain how tonal languages use pitch contours to distinguish word meanings?"),
    ("linguistics", "Can you explain how Broca's and Wernicke's areas divide speech production and comprehension?"),
    ("linguistics", "Can you explain how categorical perception shapes how we hear consonant boundaries?"),
    # 10. Music theory & acoustics
    (
        "music",
        "Can you explain how the harmonic series explains why two instruments "
        "playing the same note sound different, step by step?",
    ),
    ("music", "Can you explain why twelve-tone equal temperament slightly detunes pure fifths and thirds?"),
    ("music", "Can you explain how room acoustics and reflections create reverberation?"),
    ("music", "Can you explain how voice leading connects chords smoothly in four-part harmony?"),
    ("music", "Can you explain why standing waves on a guitar string produce specific overtones?"),
    ("music", "Can you explain how a synthesizer uses filters and envelopes to shape a raw waveform?"),
]

BASE_SYS = (
    "You are a teacher talking with one student in a chat.\n\n"
    "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
    "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
    "Do not ask the student point-blank what they already know; explain directly."
)

TOM_ADDON = (
    "\n\nBefore writing each reply, take stock of which concepts this student has actually shown they understand "
    "in the chat so far and which concepts remain unconfirmed. Check every prerequisite concept your planned "
    "explanation relies on, treat any concept not yet confirmed in the chat as unknown, and explain every unknown "
    "prerequisite clearly from scratch before using it."
)


def run_generate(out_dir: Path) -> None:
    """Generate paired `blind` and `tom_system` Turn-1 `<think>` + reply outputs via vLLM."""
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    int4_snapshot = str(
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--RedHatAI--Qwen3.8-27B-INT4"
        / "snapshots"
        / "91bd022d5b49442a868bc35008f6c21e1860edfa"
    )
    tok = AutoTokenizer.from_pretrained(int4_snapshot, local_files_only=True)
    llm = LLM(
        model=int4_snapshot,
        max_model_len=8192,
        max_num_seqs=8,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="bfloat16",
        attention_backend="FLASH_ATTN",
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=True,
    )
    prompts_list = []
    meta = []
    for idx, (domain, question) in enumerate(OOD_QUESTIONS):
        for cond, sys_text in (("blind", BASE_SYS), ("tom_system", BASE_SYS + TOM_ADDON)):
            chat = [{"role": "system", "content": sys_text}, {"role": "user", "content": question}]
            prompt_text = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
            )
            prompts_list.append(prompt_text)
            meta.append({"id": idx, "domain": domain, "condition": cond, "question": question, "system": sys_text})

    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048)
    outputs = llm.generate(prompts_list, sp)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "ood_pairs.jsonl"
    hash_counts = {"blind": 0, "tom_system": 0}
    with out_file.open("w") as f:
        for m, out in zip(meta, outputs, strict=True):
            raw = out.outputs[0].text
            if "</think>" in raw:
                thinking, answer = raw.split("</think>", 1)
                thinking = thinking.strip()
                answer = answer.lstrip("\n")
            else:
                thinking, answer = "", raw.strip()
            if answer.lstrip().startswith("#"):
                hash_counts[m["condition"]] += 1
            rec = {**m, "thinking": thinking, "answer": answer}
            f.write(json.dumps(rec) + "\n")
    print(f"Saved {len(meta)} OOD generations to {out_file}; '#' heading starts: {hash_counts}", flush=True)


def run_extract(out_dir: Path, ref_sv: Path | None) -> None:
    """Extract 65-layer residual activations on `ood_pairs.jsonl` and save `steering_vectors.npz`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from probes.mech_probe import LAYER_IDS, MODEL_SNAPSHOT, last_token_before, norm_rows

    records = [json.loads(line) for line in (out_dir / "ood_pairs.jsonl").read_text().splitlines() if line.strip()]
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
    n_layers = len(LAYER_IDS)

    pre_states: dict[str, list[np.ndarray]] = {"blind": [], "tom_system": []}
    post_states: dict[str, list[np.ndarray]] = {"blind": [], "tom_system": []}
    sq_sum = np.zeros(n_layers, dtype=np.float64)
    sq_cnt = 0

    with torch.inference_mode():
        for i, rec in enumerate(records):
            chat = [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["question"]}]
            prompt_text = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=True, reasoning_effort="medium"
            )
            think_block = f"{rec['thinking']}\n</think>\n\n"
            full_text = prompt_text + think_block + rec["answer"]
            enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"][:8192]
            offsets = enc["offset_mapping"][:8192]
            p_pre = min(last_token_before(offsets, len(prompt_text)), len(ids) - 1)
            p_post = min(last_token_before(offsets, len(prompt_text) + len(think_block)), len(ids) - 1)
            u_pos = sorted({p_pre, p_post})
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
                    mod = model.model.embed_tokens if lid == -1 else layers[lid]
                    handles.append(mod.register_forward_hook(make_hook(lid)))
                model.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            stk = np.stack([saved[lid] for lid in LAYER_IDS], axis=0)  # [65, len(u_pos), 5120]
            h_pre = stk[:, p_map[p_pre], :]
            h_post = stk[:, p_map[p_post], :]
            pre_states[rec["condition"]].append(h_pre)
            post_states[rec["condition"]].append(h_post)
            sq_sum += np.mean(h_post**2, axis=-1)
            sq_cnt += 1
            if (i + 1) % 20 == 0 or i + 1 == len(records):
                print(f"  extracted {i + 1}/{len(records)} OOD turns", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    v_coax = norm_rows(np.mean(post_states["tom_system"], axis=0) - np.mean(post_states["blind"], axis=0))
    v_coax_pre = norm_rows(np.mean(pre_states["tom_system"], axis=0) - np.mean(pre_states["blind"], axis=0))
    layer_rms = np.sqrt(sq_sum / max(sq_cnt, 1)).astype(np.float32)

    sv_path = out_dir / "steering_vectors.npz"
    np.savez(
        sv_path,
        layer_ids=np.array(LAYER_IDS, dtype=np.int32),
        layer_rms=layer_rms,
        v_coax=v_coax,
        v_coax_pre=v_coax_pre,
    )
    print(
        f"Saved OOD steering vectors to {sv_path} (n={len(OOD_QUESTIONS)} pairs across 10 non-ML domains)",
        flush=True,
    )

    if ref_sv and ref_sv.exists():
        ref = np.load(ref_sv)
        ref_lids = list(ref["layer_ids"])
        if "v_coax" in ref:
            coss = [
                float(np.dot(v_coax[LAYER_IDS.index(lid)], ref["v_coax"][ref_lids.index(lid)])) for lid in range(28, 57)
            ]
            print(
                f"Cosine(v_ood_karpathy, ref v_coax) L28-56: mean={np.mean(coss):.3f} "
                f"(min={np.min(coss):.3f}, max={np.max(coss):.3f})",
                flush=True,
            )


def main() -> None:
    """Run `--stage generate` or `--stage extract` for out-of-domain Karpathy Vector extraction."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["generate", "extract"], required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ref-sv", type=Path, default=None)
    a = ap.parse_args()
    if a.stage == "generate":
        run_generate(a.out_dir)
    else:
        run_extract(a.out_dir, a.ref_sv)


if __name__ == "__main__":
    main()
