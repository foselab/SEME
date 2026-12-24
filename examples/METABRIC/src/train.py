"""Training of TVAE (ctgan package), TabSyn (official repository, run as a subprocess) and of the SDV synthesizers
CTGAN, CopulaGAN and GaussianCopula, for every run. Runs already trained with the same inputs are kept (checkpoint);
TabSyn also keeps its trained VAE when the diffusion model was interrupted."""
import gc
import json
import os
import random
import subprocess
import sys
import time
from functools import partial

import numpy as np

from . import checkpoint, data

SDV_SYNTHESIZERS = {"ctgan": "CTGANSynthesizer", "copulagan": "CopulaGANSynthesizer",
                    "gaussiancopula": "GaussianCopulaSynthesizer"}


def sdv_synthesizer(model):
    import sdv.single_table

    return getattr(sdv.single_table, SDV_SYNTHESIZERS[model])


def run_tabsyn(cfg, log_name, *args):
    """Runs a script of the TabSyn repository; its output goes to work_dir/logs/<log_name>.log."""
    log = cfg["work_dir"] / "logs" / f"{log_name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "TQDM_DISABLE": "1"}
    with open(log, "w") as f:
        proc = subprocess.run([sys.executable, *map(str, args)], cwd=cfg["external"] / "tabsyn",
                              stdout=f, stderr=subprocess.STDOUT, env=env)
    if proc.returncode:
        raise SystemExit(f"TabSyn failed: {' '.join(map(str, args))} (see {log})")


def train_key(cfg, schema, model, train):
    """Fingerprint of a training run: training rows, column types, seed and settings of the generator."""
    return checkpoint.key(checkpoint.frame_key(train), schema["num"], schema["cat"], schema["target"], cfg["seed"],
                          cfg[model])


def tabsyn_dirs(cfg, run_id):
    """Processed data, VAE and diffusion checkpoints of a TabSyn run."""
    repo, name = cfg["external"] / "tabsyn", f"run_{run_id}"
    return repo / "data" / name, repo / "tabsyn" / "vae" / "ckpt" / name, repo / "tabsyn" / "ckpt" / name


def model_files(cfg, model, run_id):
    """Files a trained run needs for sampling."""
    if model != "tabsyn":
        return [cfg["work_dir"] / "models" / f"{model}_{run_id}.pkl"]
    processed, vae, diffusion = tabsyn_dirs(cfg, run_id)
    return [processed / "info.json", vae / "decoder.pt", vae / "train_z.npy", diffusion / "model.pt"]


def train_tvae(run_id, train, schema, cfg):
    import torch
    from ctgan import TVAE

    # set_random_state covers numpy and the CPU generator only: the CUDA generator is seeded here.
    torch.manual_seed(cfg["seed"])
    model = TVAE(**cfg["tvae"], enable_gpu=torch.cuda.is_available())
    model.set_random_state(cfg["seed"])
    model.fit(train, discrete_columns=schema["cat"])
    path = cfg["work_dir"] / "models" / f"tvae_{run_id}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.atomic(path) as tmp:
        model.save(tmp)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def train_tabsyn(run_id, train, schema, cfg):
    """VAE, then diffusion model; a VAE that finished with the same inputs is kept, so an interrupted diffusion model
    does not train it again."""
    processed, vae, diffusion = tabsyn_dirs(cfg, run_id)
    common = ["--dataname", f"run_{run_id}", "--mode", "train", "--seed", cfg["seed"]]
    unit, fingerprint = f"train/tabsyn_{run_id}_vae", train_key(cfg, schema, "tabsyn", train)
    if not checkpoint.done(cfg, unit, fingerprint, processed / "info.json", vae / "decoder.pt", vae / "train_z.npy"):
        start = time.time()
        prepare_tabsyn(run_id, train, schema, cfg)
        run_tabsyn(cfg, f"tabsyn_{run_id}_vae", "main.py", "--method", "vae", *common,
                   "--vae_epochs", cfg["tabsyn"]["vae_epochs"])
        checkpoint.mark(cfg, unit, fingerprint, start)
    run_tabsyn(cfg, f"tabsyn_{run_id}_diffusion", "main.py", "--method", "tabsyn", *common,
               "--diff_epochs", cfg["tabsyn"]["diff_epochs"])
    # Snapshots saved every 1000 epochs (~40 MB each) are never used: sampling loads model.pt.
    for snapshot in diffusion.glob("model_*.pt"):
        snapshot.unlink()


def prepare_tabsyn(run_id, train, schema, cfg):
    """Training rows and description of a run in the TabSyn repository, processed by its process_dataset.py."""
    repo, name, target = cfg["external"] / "tabsyn", f"run_{run_id}", schema["target"]
    cols = list(train.columns)
    (repo / "data" / name).mkdir(parents=True, exist_ok=True)
    (repo / "data" / "Info").mkdir(parents=True, exist_ok=True)
    train.to_csv(repo / "data" / name / f"{name}.csv", index=False)
    info = {
        "name": name,
        "task_type": "binclass" if train[target].nunique() <= 2 else "multiclass",
        "header": "infer",
        "column_names": cols,
        "num_col_idx": [cols.index(c) for c in schema["num"]],
        "cat_col_idx": [cols.index(c) for c in schema["cat"] if c != target],
        "target_col_idx": [cols.index(target)],
        "file_type": "csv",
        "data_path": f"data/{name}/{name}.csv",
        "test_path": None,
    }
    (repo / "data" / "Info" / f"{name}.json").write_text(json.dumps(info, indent=4))
    run_tabsyn(cfg, f"tabsyn_{run_id}_process", "process_dataset.py", "--dataname", name)


def train_sdv(model, run_id, train, schema, cfg):
    import torch
    from sdv.metadata import Metadata

    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    metadata = Metadata.load_from_dict({"columns": {
        c: {"sdtype": "numerical" if c in schema["num"] else "categorical"} for c in train.columns}})
    synthesizer = sdv_synthesizer(model)(metadata, **cfg[model])
    synthesizer.fit(train)
    path = cfg["work_dir"] / "models" / f"{model}_{run_id}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.atomic(path) as tmp:
        synthesizer.save(tmp)


def trained(cfg, schema, model, run_id, train):
    """True when the run finished training with the same inputs and its files are still there."""
    return checkpoint.done(cfg, f"train/{model}_{run_id}", train_key(cfg, schema, model, train),
                           *model_files(cfg, model, run_id))


def train_run(cfg, schema, model, run_id, train):
    """Trains one run of a generator, unless it is already trained (checkpoint)."""
    if trained(cfg, schema, model, run_id, train):
        return
    fit = {"tvae": train_tvae, "tabsyn": train_tabsyn}.get(model, partial(train_sdv, model))
    start = time.time()
    fit(run_id, train, schema, cfg)
    checkpoint.mark(cfg, f"train/{model}_{run_id}", train_key(cfg, schema, model, train), start)


def run(cfg, df, schema, model):
    """Default run of a generator (the security splits: security.train_splits)."""
    run_id, train, _ = data.default_run(df, schema, cfg)
    checkpoint.kept(int(trained(cfg, schema, model, run_id, train)), f"train {data.MODELS[model]}")
    train_run(cfg, schema, model, run_id, train)
