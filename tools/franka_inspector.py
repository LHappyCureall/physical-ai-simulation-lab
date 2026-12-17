"""Build a self-contained inspector from the two contact runs."""
import argparse
import json
from pathlib import Path
import numpy as np


def episode(path):
    result = json.loads((path/"result.json").read_text())
    strokes = []
    for i, speed in enumerate(result["actions"]):
        with np.load(path/f"stroke{i}/trace.npz", allow_pickle=False) as data:
            s, f, v = data["state"], data["forces"], data["vision"]
        start = result["initial"][0]
        ticks = np.rint(v[:,0]*240).astype(int)
        mask = np.isfinite(v[:,1])
        obs = [[int(t), round((x-start)*1000,3)] for t,x in zip(ticks[mask], v[mask,1])]
        strokes.append(dict(command=round(speed,3), vision=obs,
                            x=np.round((s[:,0]-start)*1000,3).tolist(),
                            force=np.round(f[:,0].astype(float),3).tolist()))
    fit = result["fit"]
    return dict(strokes=strokes, success=result["success"], abort=result["reason"],
                error=result["error_mm"][0], estimates=[fit["mass_kg"],fit["mu"]] if fit else None)


def build(folder):
    plan = json.loads((folder/"plan.json").read_text())
    data = []
    for i, (_,_,mass,mu) in enumerate(plan["cases"]):
        runs = {}
        for name, path in (("initial",folder/"initial"), ("repeat",folder)):
            for policy in ("adaptive","prior"):
                runs[name+"_"+policy] = episode(path/f"{i:02d}_{policy}")
        data.append(dict(mass=mass, mu=mu, runs=runs))
    template = (Path(__file__).resolve().parents[1]/"docs/franka.template.html").read_text(encoding="utf8")
    payload = json.dumps(data, separators=(",",":"), allow_nan=False).replace("<", r"\u003c")
    (folder/"inspect.html").write_text(template.replace("__CASES__", payload), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
