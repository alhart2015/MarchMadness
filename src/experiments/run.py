"""Run a named lab experiment: python -m src.experiments.run <scratch> <name> [holdouts]."""
import json
import sys
import time

from src.experiments.check_lab import get_lab
from src.experiments.lab import metrics
from src.experiments import ideas

if __name__ == "__main__":
    scratch, name = sys.argv[1], sys.argv[2]
    holdouts = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
    lab = get_lab()
    t0 = time.time()
    pw = ideas.REGISTRY[name](lab, holdouts)
    res = metrics(pw, f"{scratch}/pw_{name}.csv")
    res["secs"] = round(time.time() - t0)
    print(f"RESULT {name} {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()})}")
