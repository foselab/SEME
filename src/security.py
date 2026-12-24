"""Security analysis with the official Synthetic-Data-Privacy code: membership inference attacks (AUC-ROC),
privacy metrics (DCR, NNDR, Privacy Loss) and utility (XGBoost, synthetic minus real) on every security split,
for every generator (data.SECURITY_MODELS: all five) and the MixUp reference. Replicates perform_attack() and
evaluate_utility() of its main.py.

The generators are trained and sampled on the security splits by train_splits, `security.workers` runs at a time (two
by default, each in its own process, sharing the GPU). The results of every split are saved in runs/security/<split>.csv
as soon as the split is done and kept when the pipeline runs again with the same inputs (checkpoint), so an
interrupted analysis resumes from the next split; MixUp draws from its own random stream in every split (seeded with
the split seed), so a resumed analysis gives the same results as an uninterrupted one. At the end all the splits go to
runs/security.csv.
"""
import multiprocessing
import multiprocessing.connection
import os
import signal
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from . import checkpoint, data

ATTACKS = ["Distance MIA", "Distribution MIA", "Monte Carlo MIA", "DOMIAS"]


def split_task(cfg, schema, model, run_id, train, n, threads):
    """Worker process of train_splits: trains one generator on one security split and samples its dataset."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C reaches the main process, which stops the workers
    signal.signal(signal.SIGTERM, signal.default_int_handler)   # stopped like Ctrl+C: TabSyn subprocess killed too
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # before torch is imported; inherited by TabSyn
        os.environ[var] = str(threads)
    warnings.filterwarnings("ignore")
    from . import generate, train as training

    try:
        training.train_run(cfg, schema, model, run_id, train)
        generate.generate_run(cfg, schema, model, run_id, n)
    except KeyboardInterrupt:   # stopped: the unfinished run has no stamp and no file, it is redone next time
        sys.exit(1)


def train_splits(cfg, df, schema):
    """Trains and samples every generator on every security split, `security.workers` runs at a time (default 2), each
    in a new process: the runs share the GPU and the CPU (threads split among the workers), and a finished process
    frees all its memory. Runs already done are kept (checkpoint); if a run fails, the running ones finish and the
    pipeline stops; stopping the pipeline stops the workers."""
    from . import generate, train as training

    workers = max(1, int(cfg["security"].get("workers", 2)))
    runs = data.split_runs(df, schema, cfg)
    todo = [(model, run_id, train, n) for model in data.SECURITY_MODELS for run_id, train, n in runs
            if not (training.trained(cfg, schema, model, run_id, train)
                    and generate.generated(cfg, schema, model, run_id, n))]
    checkpoint.kept(len(data.SECURITY_MODELS) * len(runs) - len(todo), "security models")
    ctx, threads = multiprocessing.get_context("spawn"), max(1, (os.cpu_count() or 1) // workers)
    running, failed = [], []
    try:
        while running or (todo and not failed):
            while todo and not failed and len(running) < workers:
                model, run_id, train, n = todo.pop(0)
                worker = ctx.Process(target=split_task, name=f"{data.MODELS[model]} {run_id}",
                                     args=(cfg, schema, model, run_id, train, n, threads))
                worker.start()
                running.append(worker)
            ready = multiprocessing.connection.wait([w.sentinel for w in running])
            for worker in [w for w in running if w.sentinel in ready]:
                worker.join()
                running.remove(worker)
                if worker.exitcode:
                    failed.append(worker.name)
    finally:   # interrupted: stop the workers still running
        for worker in running:
            worker.terminate()
        for worker in running:
            worker.join()
    if failed:
        raise SystemExit(f"Security models failed: {', '.join(failed)} (error above; the finished runs are kept)")


def encode(frames, cat):
    """Label-encodes the categorical columns on the union of all frames, as DataPreprocessor of the official code."""
    frames = [f.copy() for f in frames]
    for c in cat:
        encoder = LabelEncoder().fit(pd.concat([f[c] for f in frames]))
        for f in frames:
            f[c] = encoder.transform(f[c])
    return frames


def evaluate(run_id, train, holdout, synthetic, schema, cfg, seed):
    """Rows of one split: attacks, privacy and utility metrics of MixUp and of every generator."""
    import generators
    from attack import (DOMIAS, DistanceBasedMembershipInference, DistributionBasedMembershipInference,
                        MonteCarloMembershipInference, PrivacyMetricsEvaluator)
    from utility import UtilityEvaluator

    sec = cfg["security"]
    frames = data.impute(schema["num"], train, holdout, *synthetic.values())
    train, holdout, *synthetic_enc = encode(frames, schema["cat"])
    generators.rng = np.random.default_rng(seed)   # module-level stream of MixupDataGenerator
    mixup = generators.MixupDataGenerator(integer_columns=schema["cat"])
    mixup.train(train)
    n_sample, n_ref = round(sec["sample_frac"] * len(train)), round(sec["reference_frac"] * len(train))
    rows = []
    for generator, syn in {"MixUp": mixup.generate(len(train)), **dict(zip(synthetic, synthetic_enc))}.items():
        sets = dict(training_data=train, test_data=holdout, synthetic_data=syn)
        attacks = [DistanceBasedMembershipInference(**sets, sample_size=n_sample),
                   DistributionBasedMembershipInference(**sets, sample_size=n_sample),
                   MonteCarloMembershipInference(**sets, sample_size=n_sample),
                   DOMIAS(**sets, reference_size=n_ref, sample_size=n_sample)]
        row = {name: a.perform_inference()["AUC-ROC"] for name, a in zip(ATTACKS, attacks)}
        row["Mean AUC"] = sum(row.values()) / len(ATTACKS)
        privacy = PrivacyMetricsEvaluator(**sets).compute_privacy_metrics()
        row.update({"DCR": privacy["DCR_Synth"], "NNDR": privacy["NNDR_Synth"], "Privacy Loss": privacy["Loss"]})
        row.update(zip(["dAccuracy", "dF1", "dAUC"], UtilityEvaluator(**sets, label=schema["target"]).evaluate()))
        rows.append({"Split": run_id, "Generator": generator, **row})
    return pd.DataFrame(rows)


def run(cfg, df, schema):
    sys.path.insert(0, str(cfg["external"] / "Synthetic-Data-Privacy"))
    sec, syn_dir, out = cfg["security"], cfg["work_dir"] / "synthetic", cfg["work_dir"] / "security"
    out.mkdir(parents=True, exist_ok=True)
    splits, kept = [], 0
    for (run_id, train, holdout), seed in zip(data.security_splits(df, schema, cfg), sec["split_seeds"]):
        paths = {data.MODELS[m]: syn_dir / f"{m}_{run_id}.csv" for m in data.SECURITY_MODELS}
        path, unit = out / f"{run_id}.csv", f"security/{run_id}"
        fingerprint = checkpoint.key(checkpoint.frame_key(train), checkpoint.frame_key(holdout),
                                     {name: checkpoint.file_key(p) for name, p in paths.items()}, schema["num"],
                                     schema["cat"], schema["target"], sec["sample_frac"], sec["reference_frac"], seed)
        if checkpoint.done(cfg, unit, fingerprint, path):
            kept += 1
        else:
            start = time.time()
            synthetic = {name: data.read_synthetic(p, schema) for name, p in paths.items()}
            with checkpoint.atomic(path) as tmp:
                evaluate(run_id, train, holdout, synthetic, schema, cfg, seed).to_csv(tmp, index=False)
            checkpoint.mark(cfg, unit, fingerprint, start)
        splits.append(pd.read_csv(path))
    checkpoint.kept(kept, "security")
    results = pd.concat(splits, ignore_index=True)
    results.to_csv(cfg["work_dir"] / "security.csv", index=False)
    grouped = results.drop(columns="Split").groupby("Generator", sort=False)
    mean, std = grouped.mean().T, grouped.std().T
    return mean.map("{:.3f}".format) + " ± " + std.map("{:.3f}".format)
