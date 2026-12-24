"""Generation of the synthetic datasets: n_samples rows for the default run, |train| rows for every security split,
rounded and with the missing values put back as in the real data (data.finalize). Datasets already generated from the
same trained model (same training stamp) are kept (checkpoint)."""
import time
from functools import partial

from . import checkpoint, data
from .train import run_tabsyn, sdv_synthesizer


def generate_tvae(run_id, n, path, cfg):
    import torch
    from ctgan import TVAE

    torch.manual_seed(cfg["seed"])
    model = TVAE.load(cfg["work_dir"] / "models" / f"tvae_{run_id}.pkl")
    model.sample(n).to_csv(path, index=False)
    del model
    torch.cuda.empty_cache()


def generate_tabsyn(run_id, n, path, cfg):
    run_tabsyn(cfg, f"tabsyn_{run_id}_sample", "main.py", "--dataname", f"run_{run_id}", "--method", "tabsyn",
               "--mode", "sample", "--num_samples", n, "--save_path", path.resolve(), "--seed", cfg["seed"])


def generate_sdv(model, run_id, n, path, cfg):
    import torch

    # The fixed sampling seed of SDV does not cover the torch generator: unseeded, every process samples differently.
    torch.manual_seed(cfg["seed"])
    synthesizer = sdv_synthesizer(model).load(cfg["work_dir"] / "models" / f"{model}_{run_id}.pkl")
    synthesizer.sample(n).to_csv(path, index=False)


def unit(cfg, schema, model, run_id, n):
    """(output file, checkpoint unit, fingerprint) of the generation of one run: a model trained again is sampled
    again."""
    trained = checkpoint.saved(cfg, f"train/{model}_{run_id}")
    return (cfg["work_dir"] / "synthetic" / f"{model}_{run_id}.csv", f"generate/{model}_{run_id}",
            checkpoint.key(trained, n, schema["columns"], schema["decimals"]))


def generated(cfg, schema, model, run_id, n):
    """True when the run was sampled from its current trained model and its dataset is still there."""
    path, name, fingerprint = unit(cfg, schema, model, run_id, n)
    return checkpoint.done(cfg, name, fingerprint, path)


def generate_run(cfg, schema, model, run_id, n):
    """Samples n rows from one trained run of a generator, unless already done (checkpoint)."""
    if generated(cfg, schema, model, run_id, n):
        return
    path, name, fingerprint = unit(cfg, schema, model, run_id, n)
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = {"tvae": generate_tvae, "tabsyn": generate_tabsyn}.get(model, partial(generate_sdv, model))
    start = time.time()
    with checkpoint.atomic(path) as tmp:
        sample(run_id, n, tmp, cfg)
        data.finalize(data.read_synthetic(tmp, schema), schema).to_csv(tmp, index=False)
    checkpoint.mark(cfg, name, fingerprint, start)


def run(cfg, df, schema, model):
    """Default run of a generator (the security splits: security.train_splits)."""
    run_id, _, n = data.default_run(df, schema, cfg)
    checkpoint.kept(int(generated(cfg, schema, model, run_id, n)), f"generate {data.MODELS[model]}")
    generate_run(cfg, schema, model, run_id, n)
