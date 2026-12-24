"""Single entry point of the METABRIC example: trains every generator, generates its synthetic datasets and prints the
analyses, with the settings of config.yaml and the column types of columns.yaml. Compared with the main.py of the
package it has two more steps, the clinical analyses of src/clinical.py and, with --plot, the figures of the paper
(src/plots.py, in plots/).

The pipeline can be stopped (Ctrl+C or kill <pid>) and resumed: the same command keeps every model, synthetic dataset
and security split already finished with the same inputs (src/checkpoint.py) and goes on from there.

    python main.py [--security | --security-only] [--plot]
"""
import argparse
import os
import signal
import time
import warnings
from functools import partial
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def load_config(security=False, security_only=False):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["columns"] = yaml.safe_load((ROOT / "columns.yaml").read_text())
    cfg["input"], cfg["work_dir"], cfg["external"] = ROOT / "data" / "dataset.csv", ROOT / "runs", ROOT / "external"
    cfg["security"]["enabled"] = security or security_only
    cfg["security"]["only"] = security_only
    cfg["plots"] = ROOT / "plots"
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--security", action="store_true", help="also run the security analysis (every generator)")
    group.add_argument("--security-only", action="store_true",
                       help="only the security analysis: trains and samples the security splits of every generator; "
                            "the default run (runs/synthetic/*_default.csv) and its analyses are left untouched")
    parser.add_argument("--plot", action="store_true",
                        help="also draw the figures of the paper in plots/, from the values saved in runs/")
    args = parser.parse_args()
    cfg = load_config(args.security, args.security_only)

    warnings.filterwarnings("ignore")
    # ctgan transforms 500+ rows with one process per CPU (~5 GB on 12 CPUs); one in-process worker gives the same data.
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    from src import clinical, data, generate, plots, security, stats, train

    df, schema = data.load(cfg)
    steps = []
    if not cfg["security"]["only"]:   # default run of every generator
        for model, name in data.MODELS.items():
            steps.append((f"train {name}", partial(train.run, cfg, df, schema, model)))
            steps.append((f"generate {name}", partial(generate.run, cfg, df, schema, model)))
    if cfg["security"]["enabled"]:   # every generator on the security splits, security.workers at a time
        steps.append(("security models", partial(security.train_splits, cfg, df, schema)))
        steps.append(("security", partial(security.run, cfg, df, schema)))
    if not cfg["security"]["only"]:
        steps.append(("stats", partial(stats.run, cfg, df, schema)))
        steps.append(("clinical", partial(clinical.run, cfg, df, schema)))
    if args.plot:
        steps.append(("figures", partial(plots.run, cfg)))
    # kill <pid> stops like Ctrl+C: the workers and their TabSyn subprocesses are stopped too, finished work is kept
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        for i, (label, step) in enumerate(steps, 1):
            start = time.time()
            table = step()
            print(f"[{i}/{len(steps)}] {label} done ({time.time() - start:.0f}s)", flush=True)
            if table is not None:
                print(f"\n{table.to_string()}\n", flush=True)
    except KeyboardInterrupt:
        raise SystemExit("\nInterrupted: the finished work is kept in runs/, the same command resumes from there")


if __name__ == "__main__":
    main()
