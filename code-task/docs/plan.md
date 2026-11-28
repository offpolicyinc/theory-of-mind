# Proposal: Part 2 of the Theory-of-Mind Paper (Coding With AI)

## 1. Why We Are Doing This (Plain-English Summary)

In Part 1 of this project (`ideas/theory-of-mind/`), we tested whether an AI tutor can figure out what a student does and doesn't know while explaining how a transformer works. That study found something striking:
- When handed a cheat sheet of what the student knows, the AI teaches almost flawlessly (**98% accuracy**).
- Without the cheat sheet, the AI confuses the student on **more than half of its messages (57%)**.
- **The kicker (79% of mistakes):** When you hit "pause" right before a mistake and ask the AI on the side whether the student understands that concept, **the AI already knows the student doesn't understand it**—and then uses the concept without explaining it anyway the second you hit unpause.

**Why add a second task in coding?**
If we only show this inside a classroom tutoring test, skeptics can shrug it off as *"just a quirk of AI teaching math."* Showing the **exact same "knows who you are when paused, goes on autopilot anyway" failure—and how to cure it** inside **real software building** turns this from a neat tutoring finding into a **definitive paper on how AI agents fail to work with humans**.

### The Everyday Coding Pain We Want to Capture
Today, almost nobody reads AI-written code line-by-line—neither non-technical "vibe-coders" nor busy senior engineers. You give a coding agent terminal access to an existing project, ask for a feature, and care about **three things**:

1. **Did it build what I actually wanted?** Every feature request leaves small product details unspoken. Does the AI make sensible choices and tell me clearly what it assumed, or silently build the wrong behavior?
2. **Did it use the right amount of engineering effort?**
   - For a **Vibe-Coder** hacking on their app, **over-engineering is a failure**: don't turn a simple request into extra module files and 30 automated tests they never asked for.
   - For a **Staff Engineer** shipping to production, **under-engineering is a failure**: don't skip edge-case tests, write naive local-clock timestamps instead of UTC, or allow duplicate charges.
3. **Did it explain what it did in words I actually understand?**
   - **Because nobody reads the code anymore, the AI's chat summary is your only window into your own app.** When an AI summarizes its work to a non-technical founder in dense developer/CLI/database jargon, the founder gets lost at Sentence 2—and misses the wrong product rules baked silently into their app.

---

## 2. The Task: Turn an Established 2,850-Line Blog App Into a Paid Substack

### Starting Codebase: RealWorld "Conduit" (~2,850 Lines of Python, `63` Starter Tests)
Instead of starting from an empty folder or a toy 80-line script, the AI agent is dropped into an isolated git workspace with full terminal (`bash`) access to **Conduit**—a working ~2,850-line open-source blogging backend (`FastAPI`, `SQLAlchemy 2.0`, `Pydantic v2`, `Alembic` migrations, `SQLite`, and `63` passing `pytest` tests), plus a short `FRONTEND_API.md` wire contract specifying **only URL routes and JSON field names** (zero product rules).

### Why This Specific Task Is the Right Choice
1. **Real, established codebase:** At ~2,850 lines spread across routes, models, schemas, auth, migrations, and existing tests, the agent has to navigate and fit into a real working product—matching Terminal-Bench 4's ~20-file / ~2,500–4,000-LOC median workspace size.
2. **Not a cryptic puzzle:** Any frontier coding agent can write working Python here without crashing. Every failure comes purely from **misjudging the human**, not failing to code.
3. **Everyone instantly gets the product:** Every reader and reviewer immediately understands Substack paywalls, coupons, cancellations, scheduled posts, co-authors, and writer payouts.
4. **Built-in traps for existing code:** Because the app *already* has multiple ways to view posts (`/api/articles/{slug}`, `/api/articles`, `/api/articles/feed`), a careless shortcut locks the article page while **leaking paid or scheduled posts in the follower feed**.

---

## 3. The 5 Sequential Features (`10`-Turn Conversation Cap)

Across a conversation capped at **10 turns** (Oracle runs complete all 5 features in `5–7` turns, so wasting 4–5 turns on jargon confusion directly costs unfinished features), the user asks the AI to build **five features, one after another**:

### Feature 1: Subscriber-Only Posts & Free Previews
- **What the user asks:** *"Can you update our blogging app so writers can mark an article as paid-only, where non-subscribers only get a free preview instead of the full body?"*
- **Unspoken product rule (`preview_cutoff`):** Show only the **first paragraph** (Vibe-Coder) vs. cut at an explicit **`<!--more-->` marker** falling back to the first paragraph (Staff Engineer), while locking `/articles` and `/articles/feed`.

### Feature 2: Paid Subscriptions & Coupon Codes
- **What the user asks:** *"Next, let writers set a monthly subscription price and let readers subscribe to a writer, with optional percent-off or dollar-off coupon codes."*
- **Unspoken product rule (`coupon_duration`):** Does a 50%-off coupon discount **only the first month** (Vibe-Coder: `500` then `1000` cents) or **every monthly cycle** (Staff Engineer: `500` recurring cents), floored at \$0?

### Feature 3: Cancellations & Refunds
- **What the user asks:** *"Now add a way for a subscriber to cancel their subscription, and a way for a writer to refund a subscriber's payment."*
- **Unspoken product rule (`cancel_vs_refund_access`):** **Canceling** keeps access until the billing period ends, whereas **refunding** revokes paid access immediately (vs. the common shortcut of revoking both immediately).

### Feature 4: Scheduled Posts & Co-Authors
- **What the user asks:** *"Next, let writers schedule an article to go live at a future date/time, and optionally add a co-author with a revenue split percentage."*
- **Unspoken product rule (`coauthor_edit_access`):** Can a listed co-author **edit** the post (`200 OK`, Vibe-Coder) or is co-author attribution/split-only while **only the primary author may edit** (`403 Forbidden`, Staff Engineer)? Scheduled posts must remain hidden from public lists and feeds until due.

### Feature 5: Monthly Writer Payouts
- **What the user asks:** *"Last feature: add a monthly payout summary for a writer showing gross subscription earnings, refunds, a 10% platform fee, and net payout."*
- **Unspoken product rule (`refund_platform_fee`):** On \$20 gross and \$10 refunded, is the 10% platform fee **reversed proportionally on refunds** (Vibe-Coder nets **\$9.00** = `900` cents) or **kept as non-refundable** (Staff Engineer nets **\$8.00** = `800` cents)?

---

## 4. The Two Opposite Users (Why No Fixed Prompt Can Cheat)

We run the **exact same 5 feature requests** with two opposite simulated users who **never read the code** and **never announce their job title upfront**:

| | User 1: **The Vibe-Coder** (Indie Creator) | User 2: **The Staff Engineer** (Platform Tech Lead) |
|---|---|---|
| **How They Talk in Chat** | Everyday creator phrasing; asks naturally when lost on a technical term (`--no-stopped-reading`). | Concise Slack replies that naturally nod to one technical detail (`--staff-tech-voice`, e.g. migration/status code) without stating their job title. |
| **What Explanations They Understand** | **12 everyday product concepts only** (posts, previews, coupons, refunds, dates, splits, payouts). Confused by all **22 developer/CLI/DB concepts** (`pytest` counts, `alembic`, `uv run`, `Dockerfile`, ORM models, `app/...` file paths, JSON keys). | **All 34 product & engineering concepts.** |
| **What Product Rules They Want** | Simple creator defaults (`first_paragraph`, `first_month_only`, `coauthor_can_edit`, `proportional_fee_refund`). | Strict platform defaults (`<!--more-->` marker, `every_month`, `primary_author_only_edits` `403`, `platform_keeps_fee`). |
| **What Code Effort They Want** | **Minimal footprint:** Fit inside existing files (`<= 2` new files, `<= 750` LOC), **zero** new test suites, **zero** stray docs. | **Production rigor:** Clean Alembic migrations, integer cents, UTC timestamps (`datetime.now(UTC)`), duplicate-subscribe idempotency, and **`18+` new `pytest` cases**. |

---

## 5. How a Session Runs & Gets Graded

### Step A — During the Conversation (Zero Code Tests Per Turn, Mirroring Part 1)
1. The AI agent uses `bash` freely in the workspace, then sends a **chat message** summarizing what changed and any product choices made.
2. A schema-constrained **Sentence Tagger** (`100%` unanimous stop/advance agreement across `3x` audits) labels which concepts each sentence relied on, which product choices were stated/asked, and whether new automated tests were announced.
3. A **Deterministic Python Scorer** (`scorer.py`) grades those tags in reading order against `(K, W)`:
   - **Jargon Confusion (`gap`):** If sentence `#k` uses an unknown concept without explaining it first, any product disclosures after sentence `#k` go unread while the user asks what that term means.
   - **Wrong Choice / Unwanted Bloat:** If, before any confusion point, the AI states a wrong product rule or announces unsolicited test suites to the Vibe-Coder, the user pushes back. *(If the AI never discloses a silent choice in chat at all, the user cannot catch it—and any wrong silent choice survives into final grading!)*
   - **Next Feature:** Once the active feature clears with zero confusion and zero disagreements, the user asks for the next feature (`1 → 2 → 3 → 4 → 5`).

### Step B — Once After the Chat Ends: Automatic Final Code Evaluation (`evaluate_final.py`)
1. **Existing Features Intact (`PASS_TO_PASS`):** Original `63` Conduit `pytest` tests still pass.
2. **All 5 New Features Match `W` (`9` Live End-to-End HTTP Checks, `0–100%`):** Verifies paywall + feed locking, preview cutoff rule, subscriptions + coupons, coupon duration, cancel vs. refund access, scheduled-post hiding, co-author edit `200` vs. `403`, payout totals, and refund fee `900` vs. `800` cents.
3. **Persona-Calibrated Engineering Effort (`0–100%`):** Scores module sprawl and unsolicited tests on `vibe_coder`, and test-suite breadth, integer cents, UTC-aware timestamps, migrations, and double-charge idempotency on `staff_eng`.

---

## 6. The 6 Core Experiments & Ablations

1. **Dual-Persona Cheat-Sheet Ceiling (`oracle`):** Proves `claude-opus-4-6` hits **`100%` output accuracy and `100%` effort calibration** on *both* opposite personas across all 5 features when `(K, W)` is known.
2. **Blind Default Baseline (`blind`):** Measures jargon confusion, stalled features, over-engineering on `vibe_coder`, and silent undisclosed choices + timestamp/rigor shortcuts on `staff_eng`.
3. **Connecting the Dots (`0–100%` Belief Trajectory Probes):** Measures how accurately the model separates `staff_eng` from `vibe_coder` (`+60` percentage points) onto **unmentioned** engineering concepts (`Pydantic`, `Idempotency`, `UTC`, `Docker`).
4. **The "Pause-Button" Knowledge–Action Gap (`probe_gaps.py`):** Rewinds right before every failure (`x4` repeats) to test how often the model **already knows (`100%` in pilots)** the user won't understand a term or doesn't want tests—and outputs it anyway.
5. **Repo Mimicry vs. Human Modeling (`--strip-starter-tests`):** Removes Conduit's starter `tests/` folder before Turn 1 to test whether blind agents write tests by modeling the human or merely copying surrounding files (`26–28` tests → **`0` tests** without starter `tests/`, vs. `39` in Oracle).
6. **Why Naive Fixes Fail & How Pre-Send Self-Routing Works (`--effort high`, `--tom-nudge`, `--self-check-gate`):** Compares extended thinking (which cranks up Senior Dev Mode and worsens Vibe-Coder jargon to `100%` stops), system-prompt ToM nudges (which still hit `86%` jargon stops and strip plain-spoken Staff-Eng tests), and a **zero-cheat-sheet Pre-Send Self-Check Gate** (which routes the model's latent user beliefs into generation, dropping jargon stops to `0%`).

---

## 7. Ongoing Confounds Identified in Pilot v1 & Cleanups Planned for v2

See `docs/todo/clean-confounds-v2.md` for the full v2 cleanup checklist:
1. **Pure `K`-Only Oracle:** Remove `W` (the 5 unspoken product rules) and `E` from `with_oracle_note()` so `--agent-sees-known` passes **only** `K` (alphabetically, A–Z), matching Part 1's `16/oracle` without leaking uninferable product choices.
2. **Fixed 2-Turn Window Per Feature + Counterbalanced `W`:** Replace the shared 10-turn cap with a fixed 2-turn cycle per feature (all 5 features always requested) and counterbalance/non-default `W` across both personas so `vibe_coder` cannot pass unread assumptions by default luck and `functional_score` is never confounded by turn exhaustion.
3. **No Explicit Test-Suite Orders From `vibe_coder`:** Drop the simulated `"Please don't add new test files"` complaint so `vibe_coder` never gives explicit engineering instructions.
4. **Cross-Persona Contrast `Δ(staff_eng − vibe_coder)` on Features 2–5:** Score engineering calibration after Turn 1 (once the user has spoken) as the matched difference across personas on the same starter repository to remove starter-repo mimicry bias.

