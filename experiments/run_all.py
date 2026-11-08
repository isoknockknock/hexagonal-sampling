"""Reproduce every experiment, figure and table (about 15 min on one CPU core).

    python experiments/run_all.py            # everything
    QUICK=1 python experiments/run_all.py    # 2 scenes only, for a smoke test
"""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
steps = [("exp1_isotropy.py", {}), ("exp2_edges.py", {}), ("exp3_natural.py", {"RECON": "spline"}),
         ("exp3_natural.py", {"RECON": "jinc"}), ("exp4_morphology.py", {}), ("exp5_sampling.py", {}),
         ("exp6_cost.py", {}), ("make_figures.py", {})]
quick = os.environ.get("QUICK") == "1"
if quick:
    # A partial two-scene run must not overwrite publication figures/tables.
    steps = [step for step in steps if step[0] != "make_figures.py"]
for script, env in steps:
    print(">>", script, env, flush=True)
    subprocess.run([sys.executable, os.path.join(here, script)], check=True, cwd=here, env={**os.environ, **env})
if quick:
    print("quick smoke run complete; figures/tables were not regenerated from partial Exp 3 data")
else:
    print("done: see results/ (CSV, figures/, tables/)")
