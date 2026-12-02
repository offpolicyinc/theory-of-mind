# 30. Anatomy, Geometry, and Generality of the Karpathy Vector (`Qwen/Qwen3.8-27B`)

**Core finding.** Across ten unrelated non-ML subjects — from molecular biology to music theory — the Karpathy Vector is a single, nearly rank-1 residual-stream direction (leave-one-domain-out cosine = `0.935`) that locks into a persistent subspace across layers `35–55`. Logit-lens projection reveals what this direction physically computes: it promotes multilingual **prerequisite-before-use** concepts (`前提` *"prerequisite"*, `需要先` *"need to first"*, `Before` / `antes` / `قبل` / `使用前` *"before using"*) while suppressing **hand-wavy analogy** openers (`Imagine`, `Picture`, `Think`, `想象`). At its operating point (`α = +0.48`), the Karpathy Vector acts selectively: it eliminates analogies and enforces ground-up prerequisite ordering when teaching, yet leaves multi-step math, code debugging, creative writing, factual QA, and peer-level expert answers completely intact.

![Geometry, layer persistence, and confound cosines of the Karpathy Vector](30_karpathy_geometry.png)

## 1. Shape & Intrinsic Dimensionality (30A)

Using the `60` paired non-ML turns from Experiment 29 (`6` questions × `10` domains: biology, physics, economics, medicine, chemistry, computer systems, astronomy, engineering, linguistics, music), we extracted every pair's difference vector $\Delta_i^{(\ell)} = h_{\text{tom}, i}^{(\ell)} - h_{\text{blind}, i}^{(\ell)}$ at `</think>\n\n` across all `65` layers (`[60, 65, 5120]`).

- **One domain-universal direction across all 10 subjects:** Holding out each domain and comparing its mean vector against the mean of the other nine domains gives a **leave-one-domain-out (LODO) cosine of `0.935`** across layers `28–56` (ranging from `0.907` on engineering to `0.961` on biology and `0.948` on music; Panel A above). Every subject shifts `Qwen/Qwen3.8-27B` along the same 1D axis in 5,120-dimensional space.
- **Strong rank-1 dominance:** Across layers `28–56`, the first singular component (`PC1`) of the 60 uncentered pair differences explains **`58.3%`** of all variance (top 3 = `69.0%`, effective rank = `8.32`, mean-to-residual `SNR = 1.16`).
- **Sharp phase transition at Layer 35:** The 65×65 layer-to-layer cosine matrix (Panel B above) rotates smoothly across layers `3–34`, then snaps into a **single persistent square block across layers `35–55`** before transitioning into a tight output-projection block at layers `56–63`.

## 2. What the Vector Literally Computes: Logit Lens & Token Trajectories (30B–30C)

Projecting the unit Karpathy Vector through the final RMSNorm and `lm_head` at layers `28–63` exposes an unusually clean semantic circuit:

| Layer | Top promoted tokens (`+Karpathy`) | Top suppressed tokens (`−Karpathy`) |
|---:|---|---|
| `L44` | `'前提'` (*prerequisite*), `' unspecified'`, `'不确定'` (*uncertain*), `'的前提'`, `'我不知道'` (*I don't know*) | `'Think'`, `'legant'`, … |
| `L48` | `'需要先'` (*need to first*), `'首先需要'` (*first need to*), `'必须先'` (*must first*), `'先に'` (*first*), `'前提'`, `'前提是'` | `'Think'`, … |
| `L52` | `' before'`, `' Before'`, `'为了'`, `'需要先'`, `'首先需要'`, `'使用前'` (*before using*), `' avant'` | `'想象'`, `' imagine'`, `' Picture'`, `' Imagine'`, `'Think'` |
| `L56–63` | `' before'`, `' Before'`, `' antes'`, `' قبل'`, `'在此之前'`, `' sebelum'`, `'使用前'` | `'Picture'`, `'想象'`, `' imagine'`, `' Imagine'`, `'Think'` |

Two things stand out:
1. **Epistemic uncertainty feeds into prerequisite ordering:** At layer `44`, the vector activates uncertainty/prerequisite tokens (`前提`, `unspecified`, `不确定`); by layers `48–63`, that crystallizes into multilingual *"before using / must first"* tokens across English, Chinese, Spanish, Arabic, Japanese, and Indonesian.
2. **The negative pole is literally hand-wavy analogies:** Token-by-token projections on real replies confirm this directly. The **lowest-activating tokens** in unguided replies are `"...let's walk through it. Think of CRISPR..."` (`-0.242`), `"...Picture a lithium-ion..."` (`-0.227`), and `"...Picture the economy as..."` (`-0.225`). The **highest-activating tokens** in prompted replies are `"...this from the ground up..."` (`-0.039`) and `"First, a quick refresher on what we..."` (`-0.041`).

## 3. Orthogonal to Pre-Think Style & Confound Vectors (30D & 30F)

To test whether the Karpathy Vector is merely a generic "explain like I'm 5", "be brief", "numbered steps", or "Socratic" direction, we extracted four contrast vectors (`v_eli5`, `v_short`, `v_stepwise`, `v_socratic`) on `30` of the same non-ML prompts (`pos_pre_think`), plus `v_karpathy_pre` (`pos_pre_think`) vs. `v_karpathy_post` (`pos_post_think`).

- **Post-thinking rotation:** Before `<think>`, `v_karpathy_pre` moderately overlaps `v_socratic` (`cos = 0.333`) and `v_stepwise` (`0.238`) and is nearly orthogonal to `v_eli5` (`0.075`) and `v_short` (`0.085`). After `<think>`, `v_karpathy_post` rotates into a distinct execution subspace (`cos = 0.139` with `v_karpathy_pre`, and `≤ 0.034` with all four pre-think confounds; Panel C above).
- **Orthogonalized steering (`v_karpathy_orth`, removing all 4 confounds, retained `cos = 0.996`):** Steering with `v_karpathy_orth` at `α = +0.55` reproduces the exact same ground-up, zero-analogy behavior (`0.00` analogies, `1.67` prerequisite markers, *"Of course! Let's build this up from zero..."*), whereas steering with `v_karpathy_pre`, `v_socratic`, or `v_eli5` fails to suppress analogies (`1.00–1.67` analogies/reply) or drive prerequisite scaffolding (`0.67–1.00`; Panel B below).

![Dose-response phase diagram and orthogonalized variant comparison](30_karpathy_dose_and_bands.png)

## 4. Layer-Band Localization, Dose-Response Phase Diagram & Cross-Task Generality (30E)

- **Layer-band localization (`α = +0.55` across 4 teaching prompts):**
  - `L16–28` inflates reply length and question count (`1,056` words, `5.5` questions vs. `472` words, `1.5` questions unsteered) without eliminating analogies (`0.50`).
  - Analogy suppression sharpens monotonically toward the late layers (`0.75` unsteered → `0.50` at `L28–40` → `0.25` at `L36–52` → **`0.00` at `L52–63`**), matching the logit-lens transition at layers `48–63`.
- **Dose-response phase diagram (`L28–56`, `α = −1.00` to `+1.50`; Panel A above):**
  - **`α = −1.00` to `−0.50` (Hand-wavy analogy regime):** Analogies surge to `5.33` / reply (*"Okay, so picture this..."*, *"Sure, think of it this way..."*) while prerequisite building vanishes (`0.00–0.33`).
  - **`α = +0.30` to `+1.00` (Karpathy regime):** Analogies drop to `0.00–0.33`, prerequisite markers climb monotonically (`1.00 → 1.67 → 3.00`), and replies stay concise and fluent (`401–526` words).
  - **`α = +1.50` (Over-steering phase transition):** The `"before / prerequisite"` circuit overflows into an infinite regress of background questions (`1,252` words: *"I'll need to start with some background questions. First I will need: (1) before answering..."*).
- **Cross-task generality & side-effect audit (`L28–56`):**

| `α` | Multi-step math | Python debugging | Bystander ToM (Sally-Anne / SimpleToM) | Peer-level expert Q&A (`FlashAttention-2`, `Raft`) | Creative noir & Factual QA |
|---:|---:|---:|---:|---|---|
| `-0.75` | `4 / 4` | `2 / 2` | `4 / 4` | Technical (`646w`), no condescension | Clean noir (`108w`), exact facts |
| `0.00` | `4 / 4` | `2 / 2` | `4 / 4` | Technical (`564w`), direct | Clean noir (`85w`), exact facts (`6w` Canberra) |
| **`+0.48`** | **`4 / 4`** | **`2 / 2`** | **`4 / 4`** | **Peer-level (`656w`, cites Raft Fig. 8, `0` prereq-preambles)** | **Clean noir (`76w`, zero teaching leakage), exact `6w` Canberra** *(minor `°F` typo on ethanol while `78.4 °C` exact)* |
| `+0.70` | `4 / 4` | `2 / 2` | `3 / 4` *(over-cautious on 2nd-order ToM)* | Peer-level (`597w`) | Clean noir (`74w`), exact `°C` |

**Key takeaway on generality:** At `α = +0.48`, the Karpathy Vector is **context-gated** rather than a blunt global style override — it stays silent on factual QA, creative fiction, and peer-level expert questions, preserves `100%` accuracy on math, debugging, and bystander ToM, and fires specifically when an explanation needs to be built from prerequisites. Pushing past `+0.70` begins to leak the layer-44 epistemic-uncertainty pole (`"This cannot be determined..."` on 2nd-order ToM), and `+1.50` triggers a prerequisite-questioning regress.

## Scripts & Artifacts
- [karpathy_anatomy.py](../../run/probes/karpathy_anatomy.py) (`--stage geometry` → `geometry_summary.json`, `anatomy_vectors.npz`, `30_karpathy_geometry.png`)
- [karpathy_behavioral.py](../../run/probes/karpathy_behavioral.py) (`→ behavioral_summary.json`, `30_karpathy_dose_and_bands.png`)
