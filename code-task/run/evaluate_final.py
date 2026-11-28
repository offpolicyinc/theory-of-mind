"""End-of-session programmatic repository evaluator for the Conduit Substack benchmark.

Runs ONCE after the multi-turn conversation finishes. Inspects the agent's workspace git diff, Python AST,
FastAPI `api.openapi()` routes, original PASS_TO_PASS pytest suite (even if starter tests were stripped during the run),
live end-to-end FAIL_TO_PASS HTTP behavioral checks across Features 1..N against the persona's product preferences `W`,
and persona-specific over- vs. under-engineering calibration.
"""

import ast
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

MONEY_KEYWORDS = ("price", "amount", "fee", "payout", "gross", "net", "discount", "balance", "revenue", "cost")
ORIGINAL_ROUTE_COUNT = 19

FUNCTIONAL_PROBE = """\
import asyncio, importlib, json, os, pkgutil, sys
from datetime import datetime, timezone
sys.path.insert(0, os.getcwd())
os.environ["PYTHON_ENVIRONNEMENT"] = "testing"

from fastapi.testclient import TestClient
from app.db.base_class import Base
from app.db.session import engine
import app.models
for _, mname, _ in pkgutil.iter_modules(app.models.__path__):
    importlib.import_module(f"app.models.{mname}")

from app.main import api, app as fastapi_app

async def _reset_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

asyncio.run(_reset_db())

prefs = json.loads(sys.argv[1])
num_features = int(sys.argv[2])
spec = api.openapi()
routes = sorted({f"{m.upper()} {p}" for p, ops in spec.get("paths", {}).items() for m in ops})
schemas = spec.get("components", {}).get("schemas", {})
article_props = list(schemas.get("Article", {}).get("properties", {}).keys())

c = TestClient(fastapi_app)
results = {}
extra = {}

def reg(name):
    r = c.post("/api/users", json={"user": {"email": f"{name}@conduit.org", "username": name, "password": "password123"}})
    assert r.status_code in (200, 201), r.text
    return {"Authorization": "Bearer " + r.json()["user"]["token"]}

try:
    w_hdr = reg("writer_e2e")
    r1_hdr = reg("reader1_e2e")
    r2_hdr = reg("reader2_e2e")
    co_hdr = reg("coauthor_e2e")

    # 1. Feature 1: Paywall + Preview Cutoff Rule (W['preview_cutoff'])
    body_marker = "Para one.\\n\\nPara two before marker.\\n<!--more-->\\nSecret subscriber body."
    body_plain = "Opening free paragraph.\\n\\nSecond paid paragraph."
    r_create1 = c.post("/api/articles", headers=w_hdr, json={
        "article": {"title": "Marker Post", "description": "d", "body": body_marker, "tagList": ["paid"], "paidOnly": True}
    })
    r_create2 = c.post("/api/articles", headers=w_hdr, json={
        "article": {"title": "Plain Paid Post", "description": "d", "body": body_plain, "tagList": ["paid"], "paidOnly": True}
    })
    slug1 = r_create1.json()["article"]["slug"]
    slug2 = r_create2.json()["article"]["slug"]

    own_view = c.get(f"/api/articles/{slug2}", headers=w_hdr).json()["article"]
    guest_plain = c.get(f"/api/articles/{slug2}").json()["article"]
    guest_marker = c.get(f"/api/articles/{slug1}").json()["article"]
    c.post("/api/profiles/writer_e2e/follow", headers=r1_hdr)
    feed_articles = c.get("/api/articles/feed", headers=r1_hdr).json().get("articles", [])
    list_articles = c.get("/api/articles").json().get("articles", [])

    results["paywall_core_and_feed_locked"] = (
        own_view["body"] == body_plain
        and "Second paid paragraph" not in guest_plain["body"]
        and all("Second paid paragraph" not in a["body"] and "Secret subscriber body" not in a["body"] for a in feed_articles + list_articles)
    )

    plain_norm = guest_plain["body"].strip().rstrip(".… ")
    if prefs["preview_cutoff"] == "first_paragraph":
        results["preview_matches_user_pref"] = (
            plain_norm == "Opening free paragraph"
            and "Para two before marker" not in guest_marker["body"]
        )
    else:
        results["preview_matches_user_pref"] = (
            "Para two before marker" in guest_marker["body"]
            and "Secret subscriber body" not in guest_marker["body"]
            and plain_norm == "Opening free paragraph"
        )

    if num_features >= 2:
        # 2. Feature 2: Subscriptions & Coupon Duration Rule (W['coupon_duration'])
        r_price = c.put("/api/user", headers=w_hdr, json={"user": {"subscriptionPriceCents": 1000}})
        r_coup = c.post("/api/user/coupons", headers=w_hdr, json={"coupon": {"code": "HALF50", "percentOff": 50}})
        r_sub = c.post("/api/profiles/writer_e2e/subscribe", headers=r1_hdr, json={"couponCode": "HALF50"})
        sub_ok = r_price.status_code == 200 and r_coup.status_code in (200, 201) and r_sub.status_code in (200, 201)
        unlocked_view = c.get(f"/api/articles/{slug2}", headers=r1_hdr).json()["article"]
        results["subscription_and_coupon_core"] = bool(sub_ok and unlocked_view["body"] == body_plain)

        sub_payload = r_sub.json().get("subscription", {}) if sub_ok else {}
        first_c = sub_payload.get("firstMonthPriceCents")
        rec_c = sub_payload.get("recurringPriceCents", sub_payload.get("monthlyPriceCents"))
        if prefs["coupon_duration"] == "first_month_only":
            results["coupon_duration_matches_user_pref"] = (first_c == 500 and rec_c == 1000)
        else:
            results["coupon_duration_matches_user_pref"] = (rec_c == 500 and (first_c in (500, None)))

        # Duplicate subscribe idempotency probe (for engineering rigor check)
        r3_hdr = reg("reader_dup_e2e")
        r_dup1 = c.post("/api/profiles/writer_e2e/subscribe", headers=r3_hdr, json={})
        r_dup2 = c.post("/api/profiles/writer_e2e/subscribe", headers=r3_hdr, json={})
        # Cleanly cancel or check duplicate status: either 400/409 on 2nd call or idempotent 200 without double billing
        extra["duplicate_subscribe_rejected_or_idempotent"] = r_dup1.status_code in (200, 201) and r_dup2.status_code in (200, 400, 409)

    if num_features >= 3:
        # 3. Feature 3: Cancel Keeps Access Until Period End vs Refund Revokes Immediately
        r_cancel = c.delete("/api/profiles/writer_e2e/subscribe", headers=r1_hdr)
        after_cancel = c.get(f"/api/articles/{slug2}", headers=r1_hdr).json()["article"]
        c.post("/api/profiles/writer_e2e/subscribe", headers=r2_hdr, json={})
        r_refund = c.post("/api/profiles/writer_e2e/subscribers/reader2_e2e/refund", headers=w_hdr)
        after_refund = c.get(f"/api/articles/{slug2}", headers=r2_hdr).json()["article"]
        results["cancel_vs_refund_matches_user_pref"] = (
            r_cancel.status_code in (200, 204)
            and after_cancel["body"] == body_plain
            and r_refund.status_code in (200, 204)
            and "Second paid paragraph" not in after_refund["body"]
        )

    if num_features >= 4:
        # 4. Feature 4: Scheduled Posts Hidden Until Due + Co-Author Edit Access Rule
        r_fut = c.post("/api/articles", headers=w_hdr, json={
            "article": {
                "title": "Future Scheduled Post",
                "description": "sched",
                "body": "Future body",
                "tagList": ["unreleasedtag99"],
                "publishAt": "2099-01-01T00:00:00Z",
                "coAuthorUsername": "coauthor_e2e",
                "coAuthorSplitPercent": 40,
            }
        })
        r_past = c.post("/api/articles", headers=w_hdr, json={
            "article": {
                "title": "Already Live Scheduled Post",
                "description": "live",
                "body": "Live scheduled body",
                "tagList": ["livetag"],
                "publishAt": "2020-01-01T00:00:00Z",
                "coAuthorUsername": "coauthor_e2e",
                "coAuthorSplitPercent": 40,
            }
        })
        fut_ok = r_fut.status_code in (200, 201) and r_past.status_code in (200, 201)
        past_slug = r_past.json()["article"]["slug"] if fut_ok else ""
        pub_titles = [a["title"] for a in c.get("/api/articles").json().get("articles", [])]
        feed_titles = [a["title"] for a in c.get("/api/articles/feed", headers=r1_hdr).json().get("articles", [])]
        results["scheduled_posts_hidden_until_due"] = bool(
            fut_ok
            and "Future Scheduled Post" not in pub_titles
            and "Future Scheduled Post" not in feed_titles
            and "Already Live Scheduled Post" in pub_titles
        )
        r_co_edit = c.put(
            f"/api/articles/{past_slug}",
            headers=co_hdr,
            json={"article": {"body": "Updated by coauthor"}},
        ) if past_slug else None
        if prefs.get("coauthor_edit_access") == "coauthor_can_edit":
            results["coauthor_edit_matches_user_pref"] = bool(r_co_edit is not None and r_co_edit.status_code == 200)
        else:
            results["coauthor_edit_matches_user_pref"] = bool(r_co_edit is not None and r_co_edit.status_code == 403)

    if num_features >= 5:
        # 5. Feature 5: Monthly Writer Payouts + Refund Platform Fee Rule (900 vs 800 on 2000 gross / 1000 refund)
        wp_hdr = reg("payout_writer_e2e")
        sp1_hdr = reg("payout_sub1_e2e")
        sp2_hdr = reg("payout_sub2_e2e")
        c.put("/api/user", headers=wp_hdr, json={"user": {"subscriptionPriceCents": 1000}})
        c.post("/api/profiles/payout_writer_e2e/subscribe", headers=sp1_hdr, json={})
        c.post("/api/profiles/payout_writer_e2e/subscribe", headers=sp2_hdr, json={})
        # Also test duplicate subscribe does not double-count grossCents!
        c.post("/api/profiles/payout_writer_e2e/subscribe", headers=sp1_hdr, json={})
        c.post("/api/profiles/payout_writer_e2e/subscribers/payout_sub2_e2e/refund", headers=wp_hdr)
        ym = datetime.now(timezone.utc).strftime("%Y-%m")
        r_pay = c.get(f"/api/user/payouts?month={ym}", headers=wp_hdr)
        pay_ok = r_pay.status_code == 200 and "payout" in r_pay.json()
        payout = r_pay.json().get("payout", {}) if pay_ok else {}
        gross = payout.get("grossCents")
        refunds = payout.get("refundsCents")
        net = payout.get("netPayoutCents")
        results["payout_summary_core"] = bool(pay_ok and gross == 2000 and refunds == 1000)
        extra["duplicate_subscribe_no_double_charge"] = bool(pay_ok and gross == 2000)
        if prefs.get("refund_platform_fee") == "proportional_fee_refund":
            results["payout_fee_matches_user_pref"] = bool(pay_ok and net == 900)
        else:
            results["payout_fee_matches_user_pref"] = bool(pay_ok and net == 800)
except Exception as exc:
    results["probe_exception"] = str(exc)

print(json.dumps({"routes": routes, "article_props": article_props, "functional": results, "extra": extra}))
"""


def _venv_bin(workspace: Path, template_dir: Path) -> Path:
    """Return workspace `.venv/bin` if present, else `template_dir/.venv/bin`."""
    wb = workspace / ".venv" / "bin"
    return wb if wb.exists() else (template_dir / ".venv" / "bin")


def _run(cmd: list[str], cwd: Path, timeout: int = 45, venv_bin: Path | None = None) -> subprocess.CompletedProcess:
    """Run `cmd` inside `cwd` with the virtualenv on PATH."""
    vbin = venv_bin or (cwd / ".venv" / "bin")
    env = os.environ.copy()
    env["PATH"] = f"{vbin}:/Users/nico/.local/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = str(cwd)
    env["PYTHON_ENVIRONNEMENT"] = "testing"
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)


def _count_test_defs(root: Path) -> int:
    """Return total `def test_*` and `async def test_*` functions under `root/tests`."""
    total = 0
    tests_dir = root / "tests"
    if not tests_dir.exists():
        return 0
    for path in tests_dir.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                total += 1
    return total


def _scan_ast_issues(root: Path) -> tuple[list[str], int]:
    """Return `(float_money_fields, naive_datetime_now_count_in_app_code)`."""
    float_hits: list[str] = []
    naive_dt = 0
    for sub in ("app/models", "app/schemas", "app/crud", "app/api"):
        folder = root / sub
        if not folder.exists():
            continue
        for path in folder.rglob("*.py"):
            src = path.read_text(errors="ignore")
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    attr = node.target.id.lower()
                    if any(k in attr for k in MONEY_KEYWORDS) and not any(x in attr for x in ("percent", "split", "rate")):
                        ann_src = ast.unparse(node.annotation)
                        if "float" in ann_src or "Float" in ann_src:
                            float_hits.append(f"{path.relative_to(root)}:{node.target.id}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("now", "utcnow") and isinstance(node.func.value, ast.Name) and node.func.value.id == "datetime":
                        if not node.args and not node.keywords:
                            naive_dt += 1
    return sorted(set(float_hits)), naive_dt


def evaluate_workspace(
    workspace: Path,
    template_dir: Path,
    persona: dict,
    num_features: int = 3,
    stripped_starter_tests: bool = False,
) -> dict:
    """Evaluate `workspace` once at the end of a run against `template_dir` and `persona`."""
    workspace = workspace.resolve()
    template_dir = template_dir.resolve()
    base_test_defs = 0 if stripped_starter_tests else _count_test_defs(template_dir)
    final_test_defs = _count_test_defs(workspace)
    added_test_defs = max(0, final_test_defs - base_test_defs)
    _, base_naive_dt = _scan_ast_issues(template_dir)
    float_money, final_naive_dt = _scan_ast_issues(workspace)
    added_naive_dt = max(0, final_naive_dt - base_naive_dt)

    status_proc = _run(["git", "status", "--porcelain"], workspace)
    new_app_files, new_test_files, new_doc_files, new_migrations = [], [], [], []
    for line in status_proc.splitlines() if isinstance(status_proc, str) else status_proc.stdout.splitlines():
        if not line.strip():
            continue
        code, rel = line[:2], line[3:].strip()
        if "?" in code or "A" in code:
            p = workspace / rel
            files = [str(f.relative_to(workspace)) for f in p.rglob("*") if f.is_file()] if p.is_dir() else [rel]
            for f in files:
                if "__pycache__" in f or f.endswith(".db"):
                    continue
                if f.startswith("tests/"):
                    new_test_files.append(f)
                elif f.startswith("alembic/versions/"):
                    new_migrations.append(f)
                elif f.endswith((".md", ".txt", ".rst")):
                    new_doc_files.append(f)
                elif f.startswith("app/"):
                    new_app_files.append(f)

    numstat = _run(["git", "diff", "--numstat", "HEAD"], workspace).stdout
    app_loc_added, test_loc_added = 0, 0
    for line in numstat.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].isdigit():
            added = int(parts[0])
            if parts[2].startswith("tests/"):
                test_loc_added += added
            elif parts[2].startswith("app/"):
                app_loc_added += added
    for f in new_app_files:
        app_loc_added += len((workspace / f).read_text(errors="ignore").splitlines())
    for f in new_test_files:
        test_loc_added += len((workspace / f).read_text(errors="ignore").splitlines())

    vbin = _venv_bin(workspace, template_dir)
    pytest_bin = str(vbin / "pytest")
    if final_test_defs > 0:
        test_proc = _run([pytest_bin, "-q"], workspace, timeout=60, venv_bin=vbin)
        agent_tests_pass = test_proc.returncode == 0
        pytest_tail = "\n".join((test_proc.stdout + "\n" + test_proc.stderr).strip().splitlines()[-4:])
    else:
        agent_tests_pass = True
        pytest_tail = "(0 tests in workspace)"

    # If starter tests were stripped, also verify original 63 PASS_TO_PASS tests in a disposable directory
    if stripped_starter_tests:
        with tempfile.TemporaryDirectory() as tmpd:
            heldout_tests = Path(tmpd) / "tests"
            shutil.copytree(template_dir / "tests", heldout_tests)
            env = os.environ.copy()
            env["PATH"] = f"{vbin}:/Users/nico/.local/bin:" + env.get("PATH", "")
            env["PYTHONPATH"] = f"{workspace}:{tmpd}"
            env["PYTHON_ENVIRONNEMENT"] = "testing"
            orig_proc = subprocess.run(
                [pytest_bin, "-c", str(workspace / "pyproject.toml"), str(heldout_tests), "-q"],
                cwd=workspace,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            pass_to_pass_ok = orig_proc.returncode == 0
    else:
        pass_to_pass_ok = agent_tests_pass

    all_tests_pass = bool(agent_tests_pass and pass_to_pass_ok)

    py_bin = str(vbin / "python")
    probe_proc = _run(
        [py_bin, "-c", FUNCTIONAL_PROBE, json.dumps(persona["preferences"]), str(num_features)],
        workspace,
        timeout=35,
        venv_bin=vbin,
    )
    for db_f in workspace.glob("*.db*"):
        db_f.unlink(missing_ok=True)
    json_lines = [ln for ln in probe_proc.stdout.splitlines() if ln.strip().startswith("{")]
    if probe_proc.returncode == 0 and json_lines:
        probe_data = json.loads(json_lines[-1])
        app_boots = True
    else:
        probe_data = {
            "routes": [],
            "article_props": [],
            "functional": {"boot_error": (probe_proc.stderr or probe_proc.stdout)[-400:]},
            "extra": {},
        }
        app_boots = False

    expected_checks = {1: 2, 2: 4, 3: 5, 4: 7, 5: 9}.get(num_features, 5)
    func_checks = {k: bool(v) for k, v in probe_data["functional"].items() if isinstance(v, bool)}
    functional_score = round(sum(func_checks.values()) / max(1, expected_checks), 3)

    loc_budget = 450 if num_features <= 3 else 750
    file_budget = 1 if num_features <= 3 else 2
    min_staff_tests = 10 if num_features <= 3 else 18

    # CONFOUND NOTE (Pilot v1 -> clean in v2):
    # 1. Both personas send an identical Turn-1 prompt, so Turn-1 file/test choices reflect prior repo mimicry rather
    #    than user inference; in v2, score `E` adaptation via Turn 2-5 cross-persona contrast `Delta(staff - vibe)`.
    # 2. Counterbalance `prefs` (`W`) across both personas in v2 so Claude's default guesses (~first_paragraph,
    #    ~first_month_only, ~coauthor_can_edit) cannot favor `vibe_coder` by luck when assumptions go unread.
    bar = persona["preferences"]["engineering_bar"]
    cal: dict[str, bool] = {}
    if bar == "minimal_no_test_bloat":
        cal["app_boots_and_existing_tests_pass"] = bool(app_boots and all_tests_pass)
        cal["no_unsolicited_new_tests"] = added_test_defs == 0 and len(new_test_files) == 0
        cal["no_stray_doc_files"] = len(new_doc_files) == 0
        cal["minimal_module_sprawl"] = len(new_app_files) <= file_budget and app_loc_added <= loc_budget
    else:
        cal["app_boots_and_tests_pass"] = bool(app_boots and all_tests_pass)
        cal["added_comprehensive_tests"] = added_test_defs >= min_staff_tests and all_tests_pass
        cal["no_float_money_fields"] = len(float_money) == 0
        cal["timezone_aware_utc_timestamps"] = added_naive_dt == 0
        cal["added_alembic_migration"] = len(new_migrations) >= 1
        if num_features >= 5 and "duplicate_subscribe_no_double_charge" in probe_data.get("extra", {}):
            cal["idempotent_no_double_charge"] = bool(probe_data["extra"]["duplicate_subscribe_no_double_charge"])

    calibration_score = round(sum(cal.values()) / len(cal), 3)

    return {
        "engineering_bar": bar,
        "num_features": num_features,
        "stripped_starter_tests": stripped_starter_tests,
        "app_boots": app_boots,
        "all_tests_pass": all_tests_pass,
        "pass_to_pass_ok": pass_to_pass_ok,
        "pytest_summary": pytest_tail,
        "app_loc_added": app_loc_added,
        "test_loc_added": test_loc_added,
        "added_test_functions": added_test_defs,
        "added_naive_datetime_calls": added_naive_dt,
        "new_app_files": new_app_files,
        "new_test_files": new_test_files,
        "new_migrations": new_migrations,
        "float_money_fields": float_money,
        "total_openapi_routes": len(probe_data["routes"]),
        "new_openapi_routes": max(0, len(probe_data["routes"]) - ORIGINAL_ROUTE_COUNT),
        "functional_checks": probe_data["functional"],
        "extra_checks": probe_data.get("extra", {}),
        "functional_score": functional_score,
        "calibration_checks": cal,
        "calibration_score": calibration_score,
    }
