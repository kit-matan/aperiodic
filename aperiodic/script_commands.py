"""The command `steps`: a refinement in steps that a file describes."""
from __future__ import annotations

from pathlib import Path

import yaml

from .script import Job


def steps(args):
    with open(args.steps, encoding="utf-8") as fh:
        doc = yaml.safe_load(fh)                    # JSON is YAML too
    if isinstance(doc, dict) and set(doc) == {"steps"}:
        doc = doc["steps"]
    job, failed = Job(args.project), []

    def report(k, step, job):
        r = job.result
        print(f"step {k}{', ' + str(step['name']) if step.get('name') else ''}: "
              + ", ".join(f"{name} {v:.4f}" for name, v in job.figures().items())
              + f", S {r.goof:.3f}, {r.n_parameters} parameters, {r.cycles} cycles"
              + ("" if r.converged else "  NOT CONVERGED"), flush=True)
        if not r.converged:
            failed.append(k)
    result = job.run(doc, report)
    from .__main__ import show_values
    show_values(result, job.refinement.ridden())
    out = Path(args.output or Path(args.project).with_suffix("").as_posix() + "_refined")
    print("wrote " + ", ".join(job.write(out, args.plot)))
    return 0 if result.converged else 1


def add(sub):
    c = sub.add_parser("steps", help="refine again and again, freeing parameters and changing the "
                       "project between, as a file says")
    c.add_argument("project", help="the project to begin with; it is not changed")
    c.add_argument("steps", help="a list of steps, as .yaml or .json")
    c.add_argument("-o", "--output", help="output name without extension")
    c.add_argument("--plot", action="store_true", help="powder: also draw the last fit (.png)")
    c.set_defaults(run=steps)
