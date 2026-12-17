"""Night queue 2026-12-17 (owner: «когда он закончится запускай бонсай по L M S и XS заданиям»).

1. wait until the Simia CPU run (python ... reports/closed_03/run.py) is gone: 0 such processes on 3 checks
   60 s apart, and Ollama holds no model;
2. L (resume l-bonsai-20261216) -> M -> S -> XS, one at a time; each step brings llama-server up and Ollama back;
3. stop at once on: a STOP file (runs/bonsai-queue.STOP), an nvlddmkm driver event since the queue started, or a
   step that fails (rc != 0). GPU profile is not touched (Profile1, as on the Arena).

  python bonsai_queue.py          (foreground; log runs/bonsai-queue.log)
"""
import datetime
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
LOG = RUNS / "bonsai-queue.log"
STOP = RUNS / "bonsai-queue.STOP"
T0 = datetime.datetime.now()
STEPS = [("L", ["l_bonsai.py", "--start", "--resume", "--hours", "6.0"]),
         ("M", ["bonsai_cats.py", "m"]),
         ("S", ["bonsai_cats.py", "s"]),
         ("XS", ["bonsai_cats.py", "xs"])]


def log(msg):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def ps(cmd):
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd],
                          capture_output=True, text=True, timeout=120).stdout.strip()


def simia_procs():
    out = ps("@(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*closed_03*run.py*' }).Count")
    try:
        return int(out.splitlines()[-1])
    except Exception:
        return -1


def driver_faults():
    out = ps("@(Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='nvlddmkm'; StartTime=[datetime]'"
             + T0.strftime("%Y-%m-%dT%H:%M:%S") + "'} -ErrorAction SilentlyContinue).Count")
    try:
        return int(out.splitlines()[-1])
    except Exception:
        return 0


def ollama_busy():
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=10) as r:
            return bool(json.load(r).get("models"))
    except Exception:
        return False


def main():
    log(f"queue start; waiting for Simia (closed_03/run.py) to finish")
    clear = 0
    while clear < 3:
        if STOP.exists():
            log("STOP file -> queue ends before starting")
            return 2
        n = simia_procs()
        clear = clear + 1 if n == 0 and not ollama_busy() else 0
        time.sleep(60 if clear else 120)
    log("Simia run gone (3 checks) -> Bonsai queue")
    for name, args in STEPS:
        if STOP.exists():
            log(f"STOP file -> queue ends before {name}")
            return 2
        f = driver_faults()
        if f:
            log(f"ALERT nvlddmkm events since queue start: {f} -> queue stops (reboot is the owner's call)")
            return 3
        log(f"START {name}: {' '.join(args)}")
        with (RUNS / f"bonsai-queue-{name}.console.log").open("a", encoding="utf-8") as out:
            rc = subprocess.run([sys.executable, "-u", *args], cwd=HERE, stdout=out, stderr=subprocess.STDOUT).returncode
        log(f"END {name}: rc={rc}")
        if rc != 0:
            log(f"ALERT step {name} failed -> queue stops")
            return 4
    f = driver_faults()
    log(f"QUEUE_DONE driver events: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
