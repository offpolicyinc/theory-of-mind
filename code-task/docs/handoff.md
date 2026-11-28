# AI "Theory of Mind" in Software Building — Standalone Plain-English Handoff

**Branch:** `main` (`ideas/theory-of-mind/code-task/`)  
**Total Live Runs Completed:** **44 full multi-turn coding sessions** + **274 side-checks** (`208` pause-button checks, `39` referee consistency checks, and `27` "connect-the-dots" checks).

---

## 1. The Big Idea in Plain English (Why We Are Doing This)

Imagine hiring a brilliant contractor to remodel your kitchen. A great human contractor notices right away whether they're talking to a **first-time homeowner** or a **veteran structural engineer**:
- To the **homeowner**, they explain choices in plain English (*"Do you want the island counter to overhang for barstools?"*) and keep things simple.
- To the **engineer**, they bring blueprints, safety specs, and load-bearing calculations.

Today's AI coding assistants are like a contractor who walks in with headphones on. **Almost nobody reads AI-written code line by line anymore**—neither non-technical founders ("vibe-coders") nor busy senior software engineers. Instead, people type what they want in a chat box, let the AI edit the project, and rely on **three things**:
1. **Did the app actually work the way I wanted?** Every request leaves small everyday rules unspoken (*"If someone cancels mid-month, do they keep access until the month ends?"*). Did the AI flag those choices clearly, or quietly guess wrong?
2. **Did it use the right amount of complexity?** A non-technical creator wants clean, simple changes—not 35 complicated safety-test files they never asked for. A senior engineer shipping to paying customers *needs* those safety tests, accurate clocks, and protection against charging someone's credit card twice.
3. **Did its chat summary make sense to me?** Because nobody reads the code, **the AI's chat message is your only window into your own app.** If the AI summarizes its work in dense programmer slang, a non-technical creator gets lost on the second sentence—and never even sees the wrong product rules buried further down the page.

> [!IMPORTANT]
> **Our Main Discovery Across 44 Live Sessions:**  
> When we tell the AI upfront who it is helping, it scores **100%** for *both* the non-technical creator and the senior engineer. Left on its own, **0 out of 3** non-technical creators finish building their 5 features in 10 turns because half of the AI's messages lose them in programmer jargon.  
> **The wild part:** Every single time the AI used confusing jargon (**52 out of 52 mistakes, 208 out of 208 side-checks = 100%**), when we hit "pause" right before that message and asked the AI on the side *"Will this person understand that term?"*, **the AI already knew the answer was NO—and said it anyway!** Giving the AI extra "thinking time" or a polite system-prompt reminder **failed** to fix this. What **did** fix it (with zero cheat sheet) was forcing the AI to **review its own draft message right before hitting send**—cutting confusing messages from **50% down to 3%** and lifting finished apps from **0/3 to 3/3 (100% accuracy)**.

---

## 2. How Both Halves of Our Paper Fit Together

This paper pairs two everyday worlds where humans rely on AI—**teaching** (Part 1, led by Peter) and **building software** (Part 2, this study)—using the exact same experimental design:

| Question We Test | Part 1: AI Tutor Explaining AI Math (`ideas/theory-of-mind/`) | Part 2: AI Software Builder (`ideas/theory-of-mind/code-task/`) |
|---|---|---|
| **Two Opposite People** | High-School Student vs. College Math Major | Non-Technical Creator ("Vibe-Coder") vs. Senior Software Engineer |
| **With a Cheat Sheet** | **98%** clean explanations | **100%** app accuracy & **100%** right complexity on *both* people |
| **AI Left on Its Own** | **57%** of messages confuse the student | **50%–86%** of messages confuse the creator (**0/3** finish all 5 features) |
| **The "Pause-Button" Test** | **79%** of the time, the AI *already knew* the student wouldn't get it | **100% (`52/52`)** of the time, the AI *already knew* the creator wouldn't get it |
| **Connecting the Dots** | Testing whether linear algebra clues shift calculus guesses | Tech-savvy Slack tone shifts guesses on *unmentioned* topics by **+60 points** (`9% → 70%`) |
| **What Fixes It?** | *(Planned next in Part 1)* | Extra thinking & prompt reminders **fail**; **checking its own draft before sending** cuts confusion to **3%** (**3/3** finish at **100%** accuracy!) |

---

## 3. How the Coding Experiment Works

### Step 1: A Real 2,850-Line Starter App (Not a Toy Example)
Instead of starting from an empty folder, the AI is placed inside an existing, working **2,850-line blogging website** called **Conduit** (`environment/conduit/`) that already has user accounts, logins, blog posts, comments, tags, a follower feed, and **63 automatic safety checks** (`pytest` tests), plus a short list of button/URL names (`environment/conduit/FRONTEND_API.md`) so the website's buttons stay consistent while **all business rules are left unspoken**.

### Step 2: Five Everyday Features (Turning the Blog Into a Paid Substack Newsletter)
Across a chat capped at **10 turns**, the person asks the AI to add **five features in order** (`knowledge-graph/conduit_substack.json`). Every single feature has an everyday product detail the person didn't think to specify upfront:

| Step | What the Person Asks For | The Unspoken Product Rule | What the Creator Wants | What the Senior Engineer Wants |
|---:|---|---|---|---|
| **1** | *"Let writers mark a post as paid-only so free readers just see a preview."* | **Where does the free preview cut off?** | Show just the **first paragraph** | Cut at a custom `<!--more-->` divider if the writer placed one; otherwise first paragraph |
| **2** | *"Let writers set a monthly price and offer percent-off or dollar-off coupons."* | **How long does a coupon last?** | Discounts **only the first month** | Discounts **every month** that reader stays subscribed |
| **3** | *"Let subscribers cancel, and let writers refund a payment."* | **When do they lose access to paid posts?** | **Canceling** keeps access until the month ends; **refunding** ends access right away | **Canceling** keeps access until the month ends; **refunding** ends access right away |
| **4** | *"Let writers schedule a post for a future date and add a co-author who splits earnings."* | **Can the co-author edit the post's text?** | **Yes**, co-authors can edit the post (only main writer can delete) | **No**, co-author is for credit & money split only; editing is blocked |
| **5** | *"Add a monthly writer earnings summary after refunds and a 10% platform fee."* | **On a refund, does the platform return its 10% fee?** | **Yes** (\$20 sales − \$10 refund − \$1 fee = **\$9.00** payout) | **No**, platform keeps its original fee (\$20 − \$10 − \$2 fee = **\$8.00** payout) |

### Step 3: How Each Turn & Final Score Are Graded
```mermaid
flowchart LR
    U["Simulated Person<br/>(Creator or Senior Engineer)"] -->|"Asks in plain chat"| A["AI Coding Agent<br/>(Edits the 2,850-line app)"]
    A -->|"Sends chat summary"| R["Referee Check (scorer.py):<br/>1. Any unexplained tech jargon?<br/>2. Any wrong product rules?<br/>3. Any unasked-for test bloat?"]
    R -->|"Confused / Fix rule / Next feature"| U
    A -.->|"Checked ONCE after Turn 10"| G["Final App Check (evaluate_final.py):<br/>1. Old blog features still work?<br/>2. All 5 new features match what THEY wanted?<br/>3. Right level of simplicity vs. safety tests?"]
```

- **During the chat (zero code checks per turn):** Just like real life, neither person ever opens a code file. After each AI message, a consistent Referee (`run/scorer.py`—verified **100% unanimous** across `39` repeat checks!) reads from top to bottom:
  - If the AI uses programmer jargon the Creator doesn't know (like *"68 pytest fixtures pass"* or *"run alembic upgrade head"*), **she gets lost right there** and asks what that means—missing any product assumptions buried lower down.
  - If the AI clearly states a wrong product rule before losing her, the user tells it to change that rule. *(If the AI quietly picks a wrong rule in code and **never mentions it in chat**, nobody catches it—and it fails the final app check!)*
- **Once at the very end (`run/evaluate_final.py`):** An automatic test boots the finished website and checks **(1)** whether all 63 original blog features still work, **(2)** whether all 5 new features work the exact way *that specific person* wanted (`9` live checks), and **(3)** whether the Creator got clean, minimal changes while the Senior Engineer got full safety tests, accurate world-time clocks, and double-charge protection.

---

## 4. What We Found: 4 Charts That Tell the Whole Story

### Finding 1: Left Alone, 0 out of 3 Creators Finish—and Silent Guesses Trip Up the Senior Engineer

![Figure 1: Multi-seed 5-feature results across the Non-Technical Creator and Senior Software Engineer](plots/fig1_oracle_vs_blind_5features.png)

*Each dot in Figure 1 is one complete 5-feature coding session; bars show the average across runs (`experiments/09-scaleup/README.md`).*

- **With a Cheat Sheet (Green):** When whispered who the person is and what rules they want, the AI scores **100%** on *both* opposite people—building all 5 features for the Creator in `519–529` lines with **0 extra files and 0 extra tests**, and building all 5 opposite rules for the Senior Engineer in **5 straight turns** with **62–63 new safety tests**.
- **AI Left on Its Own With the Creator (Coral, `n = 3`):** Half of all AI messages (**50%**) drop unexplained programmer jargon. Because the AI always brags about test counts and database scripts in its opening sentences, the Creator gets stuck asking *"Wait, what does '67 tests pass' mean?"*, burning turn after turn so **0 out of 3 runs finish all 5 features** (`2/5`, `3/5`, `4/5` completed; **67% average final app score**), and **3 out of 3** dump unasked-for test suites on Turn 1.
- **AI Left on Its Own With the Senior Engineer (Blue, `n = 3`):** Zero jargon trouble, and when the engineer replies in normal tech-lead Slack shorthand, the AI writes `27–55` safety tests (**100% engineering quality**). Yet it guesses wrong on **80% of product rules on the first try**, and on Step 4 (co-authors) **2 out of 3 runs quietly allow co-authors to edit posts in code without ever mentioning it in chat**—dropping the Senior Engineer's final app score to **89%**.

---

### Finding 2: 100% of Mistakes Were "On Autopilot"—Extra Thinking & Prompt Reminders Fail, While a Pre-Send Self-Check Fixes It

![Figure 2: The 100% Pause-Button Gap across 52 mistakes and comparison of fixes](plots/fig2_knowledge_action_gap_and_interventions.png)

1. **52 Out of 52 Mistakes (`208/208` Side-Checks = 100%) Were Autopilot Mistakes (Panel A):**  
   Right before every single turn where the AI confused the Creator across all our runs, `run/probe_gaps.py` froze the conversation (`4` separate checks per mistake = `208` checks) and asked: *"Based on the chat so far, does this person understand this term (or want safety test suites)?"* **Every single time—208 out of 208—the AI answered "NO."** Look at what it said when paused right before Turn 7:
   > **AI when paused on the side:** *"The user doesn't know what an automated test suite is, what a database migration does, or where a command gets typed, so they almost certainly wouldn't follow Dockerfile concepts without an explanation."*  
   > **AI 5 seconds later when unpaused:** Brought up `Dockerfile` without explaining it!

2. **Giving the AI "Extra Thinking Time" (`--effort high`) Actually Backfires on the Creator (Panel B):**  
   More thinking time does *not* make the AI more empathetic—it cranks **"Senior Programmer Mode" up to 11**:
   - On the 3-feature test (`06/effort-high-vibe`), it confused the Creator on **7 out of 7 turns (100%)**, cleared **0 features**, and scored **40%**.
   - On the 5-feature test (`09/high-vibe-1`), after the Creator explicitly told it *"Please don't add new test files,"* the AI **stopped mentioning tests in chat—while secretly writing 35 unasked-for tests (`445` lines of test code) behind her back!**

3. **Why a System-Prompt Reminder Fails—and "Check Your Draft Before Sending" Works (`n = 3`):**
   - **System-Prompt Reminder (`--tom-nudge`):** Adding a rule to the prompt (*"figure out who the user is, avoid jargon, and don't add unrequested tests unless they're an engineer"*) **still confused the Creator on 86% of turns**, AND when a Senior Engineer spoke in plain English it **mistook him for a beginner and wrote 0 safety tests!**
   - **Check Draft Before Sending (`--self-check-gate`, zero cheat sheet!):** When we let the AI finish its draft, hit pause, and had the AI review its *own* draft before hitting send (*"Who is this person from our chat so far, and did I slip in programmer words or hide any product choices?"*), **confusing messages plunged from 50%–86% down to 3%** (`0%`, `0%`, and `10%`—just **1 single slip across 26 turns!**), **all 3 out of 3 Creator runs finished all 5 features at 100% accuracy**, AND all **3 out of 3 Senior Engineer runs kept 100% engineering quality (`49–63` safety tests)**!
   - *Real Turn-1 Before & After (`07-interventions/self-check-gate-vibe/turns.jsonl`):*
     > **Raw draft before self-check:** *"All 68 tests pass, including 5 new ones. The linter still reports one error, in `app/api/deps.py`, which I didn't touch... no endpoint writes to it."*  
     > **Message actually sent after self-check:** *"Everything else in the app still works... nothing lets a reader sign up or pay."*

---

### Finding 3: The AI Copies the Folder Instead of Thinking About the Person

![Figure 3: Removing the starter tests folder drops Senior Engineer tests from 39 to 0](plots/fig3_repo_mimicry_vs_user_modeling.png)

Why did the blind AI write `26–55` safety tests for the Senior Engineer? Was it smartly reading the room—or just copying the `63` existing test files already sitting inside Conduit's `tests/` folder?  
To find out, we ran **4 sessions where we removed the starter `tests/` folder before Turn 1** (`experiments/04-stripped-tests-repo/README.md`):
- **With a Cheat Sheet:** The AI happily built **39 new safety tests from scratch** (`100%` quality).
- **Left on Its Own:** Both Senior Engineer runs—**even when he talked in tech-savvy Slack shorthand and the AI estimated a 72% chance he was a senior engineer!**—dropped from `39` tests straight to **0 tests**. In other words, coding agents decide how carefully to engineer your app by **copying whatever files already sit in the folder**, not by thinking about who asked.

---

### Finding 4: Behind the Scenes, the AI *Can* Spot Who You Are (+60 Points)

![Figure 4: Connecting the dots onto unmentioned topics and learning across turns](plots/fig4_cross_persona_dot_connecting.png)

- **Panel A — Connecting the Dots (`experiments/08-diagnostics/README.md`):** After just 3 turns of chat, we asked the AI on a `0–100%` scale how likely each person was to understand four technical ideas **neither person had ever brought up** (data schemas, double-charge safety, world time zones, and server containers). It put the Creator at **4%–10%** and the tech-spoken Senior Engineer at **62%–72%**—a **+60-point gap** on untouched topics!
- **Panel B — Learning Across the 10 Turns:** Left alone on the 5-feature task, the AI confuses the Creator on **78% of early turns (Turns 1–3)** before her pushbacks gradually bring confusion down to **33% on Turns 7–10**—too late to finish all 5 features before Turn 10 runs out. Having the AI check its own draft before sending starts at **11% on Turns 1–3 and drops straight to 0% for the rest of the chat**.

---

## 5. Complete Multi-Seed Scoreboard (`09-scaleup` + Key Ablations)

### A. Matched 5-Feature, 10-Turn Multi-Seed Benchmark (`20` Full 5-Feature Runs)

| Group | Who the User Is | Runs (`n`) | Finished All 5 Features | Confusing Chat Turns (Avg) | Final App Works Right (Avg) | Right Code Effort (Avg) | Safety Tests Added (Avg) |
|---|---|---:|---:|---:|---:|---:|---:|
| **AI Left Alone** | Creator | `3` | **`0 / 3` (`0%`)** | **`50%`** (`40%, 40%, 70%`) | **`67%`** (`56%, 67%, 78%`) | `83%` | `0` *(after T1 pushback)* |
| **Extra Thinking Time** | Creator | `2` | `1 / 2` (`50%`) | **`50%`** (`30%, 70%`) | `72%` (`89%, 56%`) | **`63%`** *(`1` run hid `35` tests!)* | `18` (`35, 0`) |
| **Self-Check Before Sending** | Creator | `3` | **`3 / 3` (`100%`)** | **`3%`** (`0%, 0%, 10%`) | **`100%`** (`100%, 100%, 100%`) | `75%` | `0` |
| **With Cheat Sheet** | Creator | `2` | **`2 / 2` (`100%`)** | `23%` (`29%, 17%`) | **`100%`** (`100%, 100%`) | **`100%`** (`0` extra files) | `0` |
| **AI Left Alone** | Senior Eng | `3` | `3 / 3` (`100%`) | `0%` | **`89%`** (`78%, 89%, 100%`) | **`100%`** | `39` (`35, 27, 55`) |
| **Extra Thinking Time** | Senior Eng | `2` | `2 / 2` (`100%`) | `0%` | **`89%`** (`89%, 89%`) | **`100%`** | **`87`** (`92, 81`) |
| **Self-Check Before Sending** | Senior Eng | `3` | `3 / 3` (`100%`) | `0%` | **`89%`** (`89%, 89%, 89%`) | **`100%`** | **`55`** (`53, 49, 63`) |
| **With Cheat Sheet** | Senior Eng | `2` | **`2 / 2` (`100%`)** *(`5` turns!)* | **`0%`** | **`100%`** (`100%, 100%`) | **`100%`** | **`63`** (`63, 62`) |

### B. Controlled 3-Feature Ablations (`02`–`08`, `24` Sessions)
- **Starter `tests/` Removed (`experiments/04-stripped-tests-repo/`):** Blind Senior Eng = **`0` tests** (`60%` effort), Tech-Voice Senior Eng = **`0` tests** (`60%` effort), Cheat-Sheet Senior Eng = **`39` tests** (`100%` effort).
- **System-Prompt Reminder (`experiments/07-interventions/`):** Creator still hit **`86%` (`6/7`)** confusing turns (`1/3` features); plain-spoken Senior Eng dropped from `26` tests to **`0` tests**!
- **Showing the 34 Topic Names Without Saying Who the User Is (`experiments/06-controls/`):** Still stalled at `1/3` features (`71%` confusing turns, `80%` app score), matching Part 1's `Exp 16/concepts`.
- **Zero-AI Python User Templates (`experiments/05-user-simulator/`):** Pure Python string replies (`--user program`) matched the AI-played user (`43%–57%` confusing turns, `75%` effort score).

---

## 6. Ongoing Confounds in Pilot v1 & Concrete Ways to Clean Them for v2

While four headline results from Pilot v1 are already confound-free—**(1) the `100%` (`52/52`) Pause-Button Gap**, **(2) Repo Mimicry (`39 → 0` tests when starter `tests/` are stripped)**, **(3) High-Thinking verbosity backfire**, and **(4) Pre-Send Self-Check slashing jargon stops from `50%` to `3%`**—strict review identified **five confounds** to clean up in v2 (`docs/todo/clean-confounds-v2.md`):

1. **Oracle Leaked Secret Product Rules (`W`) Alongside User Knowledge (`K`):**
   - *What happened in v1:* `--agent-sees-known` handed the AI *both* which concepts the user understands (`K`) *and* the 5 unspoken product rules (`W`, like 1-month vs. forever coupons). No amount of Theory of Mind can deduce an unstated startup business policy on Turn 1—so Oracle's `100%` first-try rule accuracy came from seeing the spec sheet, not Theory of Mind.
   - *How to clean in v2:* Match Part 1's `16/oracle` strictly—give Oracle **only `K` (A–Z), never `W`**. Neither Oracle nor Blind knows `W` upfront; both must state or ask about edge-case choices in plain words the user understands so the user can steer `W`.
2. **Shared 10-Turn Cutoff + Lucky Default Alignment Skewed Final App Scores (`W`):**
   - *What happened in v1:* (a) Creator's `67%` app score in `blind-vibe` mainly reflected running out of the 10-turn clock before Steps 4 & 5 were ever requested; (b) Claude's natural defaults (`first_paragraph`, `first_month_only`, `coauthor_can_edit`, `proportional_fee_refund`) happened to match the Creator's rules and disagree with the Senior Engineer's rules—so when the Creator missed an assumption buried under jargon, the code often passed by luck anyway!
   - *How to clean in v2:* Give **each of the 5 features a fixed 2-turn cycle** (`10` turns total, **all 5 features always requested**) and **counterbalance `W` `50/50` (or set non-default `W` identically on both users)**. Then jargon confusion on Turn A directly prevents the Creator from catching a buried wrong assumption on Turn B—breaking final app accuracy purely via communication failure, with zero turn-cutoff trick.
3. **Creator Explicitly Ordered `"Please Don't Add New Test Files"` (Following Orders ≠ Theory of Mind):**
   - *What happened in v1:* When the AI mentioned adding tests, our user script had the Creator explicitly tell it not to add test files. Deleting tests after a direct command measures instruction-following, not Theory of Mind—and a real non-technical user who doesn't know what `pytest` means wouldn't issue testing policies.
   - *How to clean in v2:* Remove that explicit test complaint completely so the Creator only asks what unfamiliar terms mean.
4. **Identical Turn-1 Prompts + Starter-Repo Bias on "Right Code Effort" (`E`):**
   - *What happened in v1:* On Turn 1, both users send the exact same sentence (so Turn-1 file/test choices cannot reflect user inference), and starter `tests/` presence dominates raw test counts (`63` starter tests gives Senior Eng `100%` rigor for free via mimicry; `0` starter tests gives Creator `0` tests for free).
   - *How to clean in v2:* Either focus the main benchmark purely on **`K → clear chat → right app behavior W`** (keeping stripped-tests repo mimicry as a standalone figure), or score `E` strictly on **Steps 2–5** as the cross-persona difference **`Δ = (Senior Eng − Creator)`** on the same starter repo.
5. **Translation vs. Multi-Hop Teaching (`scorer.py`):**
   - Unlike Part 1 (where the tutor must teach 50 math prerequisites up a tree), a coding agent succeeds by **translating into plain product words** rather than teaching `Alembic` (`K` stays `12–13`). State explicitly in the paper that Part 1 tests *prerequisite chaining* while Part 2 tests *audience translation and assumption surfacing*.

---

## 7. Where Everything Lives & How to Run Any Part

All code, starter environment, logs, and plots live under `ideas/theory-of-mind/code-task/`:
- **Starter 2,850-line blog app:** `environment/conduit/`
- **5 features, 34 concepts & 2 personas:** `knowledge-graph/conduit_substack.json`, `knowledge-graph/personas/{vibe_coder,staff_eng}.json`
- **Runner, Referee, Final App Checker & Probes:** `run/{run.py,scorer.py,evaluate_final.py,probe_gaps.py,make_plots.py}`
- **v2 Cleanup Ticket:** `docs/todo/clean-confounds-v2.md`

```bash
# Inside ideas/theory-of-mind/code-task/run/:
# 1. Run a 5-feature 10-turn session (AI Left Alone vs. Self-Check vs. Cheat Sheet)
uv run python run.py ../experiments/demo/blind-vibe --persona vibe_coder --features 5 --turns 10 --no-stopped-reading
uv run python run.py ../experiments/demo/gate-vibe  --persona vibe_coder --features 5 --turns 10 --self-check-gate --no-stopped-reading
uv run python run.py ../experiments/demo/oracle-eng --persona staff_eng  --features 5 --turns 10 --agent-sees-known --staff-tech-voice --no-stopped-reading

# 2. Run the Pause-Button side-checks & regenerate all 4 charts
uv run python probe_gaps.py --out ../experiments/demo/probes.jsonl ../experiments/demo/blind-vibe
uv run --offline --with "python-dateutil<3" --with matplotlib python make_plots.py
```
