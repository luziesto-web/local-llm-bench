"""Bonsai 2.5 27B in category L (owner 2026-12-16: «L, потом M»; plan: round2/BONSAI_CATEGORIES_PLAN.md).

Same protocol as the L final (l_final.py): High tasks H1 H2 H4 H6 H7 H9, seed 11 and seed 22, 12-minute limit,
native tools, the same budget as the other new L candidates (new_models_high_screen.py BUDGET: 32K / 16K reply).
Two configs, vendor sampling (PrismML: T1.0 top_p 0.95 top_k 20 min_p 0, the Arena setting), only think differs:
  th-vendor  think=True  (as on the Arena)
  nt-vendor  think=False (shim -> chat_template_kwargs enable_thinking=false)
Bonsai loads only in llama.cpp: Ollama is stopped and the Arena's own bring-up (bonsai_night.bring_up/down:
llama-server -c 65536 + ollama_llamacpp_shim.py on :11434) is reused unchanged. The server's context is 64K
(the shim ignores num_ctx), so Bonsai has more room than the 32K budget says; noted in the report.

Between episodes the script waits until llama-server's slot is idle: the runner calls /api/chat without
streaming, so after a 12-minute timeout llama-server can still be finishing the old reply; that wait is not
counted against the next task.

  python l_bonsai.py --dry-run
  python l_bonsai.py --preflight          one short H task per config (seed 11), run name ...-preflight
  python l_bonsai.py --start [--resume]   the full L run (24 episodes)
  python l_bonsai.py --report
"""
import argparse
import collections
import json
import sys
import time
import urllib.request
from pathlib import Path

import zoo_night as z
import high_matrix  # noqa: F401  (same -syshint patch import as the other L scripts; no syshint config here)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mastermind"))
import bonsai_night as bn  # noqa: E402

TAG = bn.TAG
KEY = "ternary-bonsai-2.5-27b"
NAME = "l-bonsai-20261216"
BUDGET = {"num_ctx": 32768, "num_predict": 16384}
VENDOR = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
CONFIGS = [("th-vendor", True), ("nt-vendor", False)]
TASKS = ("H1", "H2", "H4", "H6", "H7", "H9")
SEEDS = (11, 22)
PREFLIGHT = False


def build_plan(inv, only=None, profile="all", levels=("high",)):
    if TAG not in inv:
        raise SystemExit(f"missing tag {TAG} (is the shim up?)")
    runs = []
    seeds = (11,) if PREFLIGHT else SEEDS
    tasks = ("H1",) if PREFLIGHT else TASKS
    for cfg, think in CONFIGS:
        for seed in seeds:
            for task in tasks:
                runs.append(dict(phase=1, level="high", model_key=KEY, tag=TAG, original=TAG, config_id=cfg,
                                 think=think, options=dict(VENDOR, **BUDGET, seed=seed), seed=seed, task_id=task,
                                 contract="explicit", structured=False, deviation=False, hint=False, baked=False,
                                 tool_mode="native", purpose="Bonsai category L (preflight)" if PREFLIGHT else "Bonsai category L",
                                 est_seconds=z.runner.LEVELS["high"]["seconds"]))
    return dict(originals={KEY: TAG}, missing=[], baked=[], runs=runs)


def slot_idle(timeout=900):
    """Wait until llama-server has no request in flight (non-stream replies keep running after a client timeout)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{bn.UP_PORT}/slots", timeout=10) as r:
                slots = json.load(r)
            if not any(s.get("is_processing") for s in slots):
                return round(time.time() - t0)
        except Exception:
            return None
        time.sleep(5)
    return -1


_episode = z.runner.episode


def episode(*a, **k):
    waited = slot_idle()
    if waited:
        print(f"waited {waited}s for llama-server to finish the previous reply", flush=True)
    return _episode(*a, **k)


def report(name=NAME):
    f = z.RUNS / name / "results.jsonl"
    s = collections.defaultdict(lambda: [0, 0, 0.0, 0, []])
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        d = json.loads(line)
        if d.get("outcome", "episode") != "episode":
            continue
        r = d.get("row") or {}
        x = s[(d["config_id"], d["seed"])]
        ok = bool(r.get("automated_workflow_pass"))
        x[0] += ok
        x[1] += bool(r.get("code_pass"))
        x[2] += float(r.get("wall_seconds") or 0) / 60
        x[3] += 1
        if ok:
            x[4].append(d["task_id"])
    for (cfg, seed), x in sorted(s.items()):
        print(json.dumps(dict(config=cfg, seed=seed, W=f"{x[0]}/{x[3]}", code=x[1], minutes=round(x[2], 1),
                              solved=" ".join(sorted(x[4]))), ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hours", type=float, default=6.5)
    a = ap.parse_args()
    assert z.runner.LEVELS["high"]["seconds"] == 720
    if a.preflight:
        PREFLIGHT, NAME = True, NAME + "-preflight"
    if a.report:
        report(NAME)
        sys.exit(0)
    z.build_plan = build_plan
    if a.dry_run:
        runs = build_plan({TAG: {}})["runs"]
        for r in runs:
            print(r["config_id"], r["seed"], r["task_id"], r["think"], r["options"])
        print(len(runs), "episodes")
        sys.exit(0)
    if not (a.start or a.preflight):
        raise SystemExit("Not started: pass --start (owner go) or --preflight.")
    if (z.RUNS / NAME).exists() and not a.resume:
        raise SystemExit(f"Refusing to overwrite existing run: {NAME}")
    if z.runner.api("ps").get("models"):
        raise SystemExit("Ollama has a model loaded (another run?); wait for it to finish.")
    z.runner.episode = episode
    llama, shim = bn.bring_up(NAME)
    try:
        rc = z.run(argparse.Namespace(name=NAME, hours=a.hours, new_deadline=not a.resume, models=None,
                                      profile="all", levels=["high"]))
    finally:
        bn.bring_down(llama, shim)
    report(NAME)
    sys.exit(rc)
