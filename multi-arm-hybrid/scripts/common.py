"""Shared helpers: every run gets its own folder with its config, results
and environment, so the runs can be copied to Drive as they are."""
import json, os, platform, subprocess, sys, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def new_run(kind, config):
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + kind + "-" + uuid.uuid4().hex[:6]
    path = os.path.join(ROOT, "runs", run_id)
    os.makedirs(path, exist_ok=True)
    env = {"python": sys.version, "platform": platform.platform(), "argv": sys.argv}
    try:
        env["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                           capture_output=True, text=True).stdout.splitlines()
    except Exception:
        pass
    json.dump({"run_id": run_id, "kind": kind, "config": config, "env": env,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
              open(os.path.join(path, "run.json"), "w"), indent=2)
    return run_id, path


def append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def runs_index_add(row):
    append_jsonl(os.path.join(ROOT, "runs", "index.jsonl"), row)
