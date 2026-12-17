"""Bonsai 2.5 27B in categories M, S and XS (owner 2026-12-17: «запускай бонсай по L M S и XS заданиям ...
придется чуток подровнять контекст для мелких категорий ... прогнать надо по всем и сравнить»).

Category L is l_bonsai.py. Each category here brings llama-server up with its own context (-c), the rest of the
Arena's Bonsai settings unchanged (bonsai_night.LLAMA_ARGS, patched in memory only):
  M  (Medium, M1-M5, 15-min limit)   seeds 11 22 33, one config: the one that did better in L
                                     (nt-vendor on a tie: faster); budget 16K / 8K reply; server -c 16384
  S  (Light,  L0-L11, 5-min limit)   screen like light_matrix.py: th-vendor and nt-vendor on seed 11
                                     (th 16K/8K, nt 8K/4K, as in light_matrix), then the better one on 22 and 33;
                                     server -c 16384
  XS (SuperLight, 410 one-shot JSON requests x plain/schema) superlight.py unchanged (T0, think off, 4K/400),
                                     output in runs/superlight-bonsai-20261217; server -c 4096
Sampling: PrismML vendor T1.0 top_p 0.95 top_k 20 min_p 0 (XS keeps its own T0, as for every XS model).

  python bonsai_cats.py dry
  python bonsai_cats.py m|s|xs        (one category; refuses to overwrite a finished run, resumes an interrupted one)
"""
import argparse
import json
import sys
from pathlib import Path

import zoo_night as z
import l_bonsai as lb

bn = lb.bn
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "superlight"))
import superlight as sl  # noqa: E402

KEY, TAG = lb.KEY, lb.TAG
VENDOR = lb.VENDOR
M_NAME, S_NAME = "m-bonsai-20261217", "s-bonsai-20261217"
XS_OUT = z.RUNS / "superlight-bonsai-20261217"
M_TASKS = ["M1", "M2", "M3", "M4", "M5"]
S_TASKS = ["L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10", "L11"]
CTX = {"m": 16384, "s": 16384, "xs": 4096}


def server_ctx(ctx):
    args = list(bn.LLAMA_ARGS)
    args[args.index("-c") + 1] = str(ctx)
    bn.LLAMA_ARGS = args


def l_best():
    """Config with more W in L (seed 11 + 22); tie -> nt-vendor (faster)."""
    w = {"th-vendor": 0, "nt-vendor": 0}
    f = z.RUNS / lb.NAME / "results.jsonl"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        d = json.loads(line)
        if d.get("outcome", "episode") == "episode":
            w[d["config_id"]] += bool((d.get("row") or {}).get("automated_workflow_pass"))
    return ("th-vendor" if w["th-vendor"] > w["nt-vendor"] else "nt-vendor"), w


def ep(level, task, cfg, think, seed, budget, purpose):
    return dict(phase=1, level=level, model_key=KEY, tag=TAG, original=TAG, config_id=cfg, think=think,
                options=dict(VENDOR, **budget, seed=seed), seed=seed, task_id=task, contract="explicit",
                structured=False, deviation=False, hint=False, baked=False, tool_mode="native", purpose=purpose,
                est_seconds=z.runner.LEVELS[level]["seconds"])


def s_scores(cfg_seed=11):
    w = {}
    f = z.RUNS / S_NAME / "results.jsonl"
    for line in f.read_text(encoding="utf-8").splitlines() if f.exists() else []:
        d = json.loads(line)
        if d.get("outcome", "episode") == "episode" and d["seed"] == cfg_seed:
            r = d.get("row") or {}
            x = w.setdefault(d["config_id"], [0, 0.0])
            x[0] += bool(r.get("automated_workflow_pass"))
            x[1] += float(r.get("wall_seconds") or 0)
    return w


def plan_m(inv, only=None, profile="all", levels=("medium",)):
    cfg, _ = l_best()
    think = cfg == "th-vendor"
    runs = [ep("medium", t, cfg, think, s, {"num_ctx": 16384, "num_predict": 8192}, "Bonsai category M")
            for s in (11, 22, 33) for t in M_TASKS]
    return dict(originals={KEY: TAG}, missing=[], baked=[], runs=runs)


S_STAGE = {"n": 1}


def plan_s(inv, only=None, profile="all", levels=("light",)):
    nt, th = {"num_ctx": 8192, "num_predict": 4096}, {"num_ctx": 16384, "num_predict": 8192}
    if S_STAGE["n"] == 1:
        runs = [ep("light", t, c, k, 11, b, "Bonsai category S screen")
                for c, k, b in (("th-vendor", True, th), ("nt-vendor", False, nt)) for t in S_TASKS]
    else:
        w = s_scores()
        best = max(w, key=lambda c: (w[c][0], -w[c][1]))       # more W, then less time
        think = best == "th-vendor"
        runs = [ep("light", t, best, think, s, th if think else nt, "Bonsai category S seeds 22/33")
                for s in (22, 33) for t in S_TASKS]
    return dict(originals={KEY: TAG}, missing=[], baked=[], runs=runs)


def run_zoo(name, plan, level, hours):
    z.build_plan = plan
    z.runner.episode = lb.episode
    return z.run(argparse.Namespace(name=name, hours=hours, new_deadline=not (z.RUNS / name).exists(),
                                    models=None, profile="all", levels=[level]))


def run_xs():
    sl.OUT = XS_OUT
    sl.MODELS = [TAG]
    sl.run([TAG])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cat", choices=["dry", "m", "s", "xs"])
    a = ap.parse_args()
    assert z.runner.LEVELS["medium"]["seconds"] == 900 and z.runner.LEVELS["light"]["seconds"] == 300
    if a.cat == "dry":
        print("L best so far:", l_best())
        for name, p in (("M", plan_m), ("S1", plan_s)):
            runs = p({TAG: {}})["runs"]
            print(name, len(runs), "episodes;", runs[0]["config_id"], runs[0]["options"], [r["task_id"] for r in runs][:12])
        print("XS", sum(len(v) for v in sl.dataset().values()), "cases x", list(sl.CONFIGS), "-> ", XS_OUT)
        print("ctx:", CTX)
        return 0
    if z.runner.api("ps").get("models"):
        raise SystemExit("Ollama has a model loaded (another run?); wait for it to finish.")
    server_ctx(CTX[a.cat])
    llama, shim = bn.bring_up(f"bonsai-{a.cat}-20261217")
    try:
        if a.cat == "m":
            return run_zoo(M_NAME, plan_m, "medium", 6.0)
        if a.cat == "xs":
            return run_xs()
        S_STAGE["n"] = 1
        run_zoo(S_NAME, plan_s, "light", 4.0)
        S_STAGE["n"] = 2
        return run_zoo(S_NAME + "-s2233", plan_s, "light", 4.0)
    finally:
        bn.bring_down(llama, shim)


if __name__ == "__main__":
    sys.exit(main() or 0)
