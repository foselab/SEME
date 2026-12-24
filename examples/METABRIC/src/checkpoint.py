"""Resumable pipeline: every finished unit of work (the training or the generation of one run of a generator, the
security metrics of one split) leaves a stamp runs/done/<unit>.json with the fingerprint of its inputs. The next run
skips the units whose stamp matches and whose files are still there, and redoes the others: an interrupted pipeline
(Ctrl+C, kill, crash) resumes with the same command from the last finished unit, while a changed input (dataset,
columns.yaml, a setting of config.yaml used by the unit) is never served from a stale result. Files are written under
a temporary name and renamed when complete, so an interruption never leaves a half-written file behind.

Code changes are not detected: after changing the code of a step, delete runs/done/ (or its subfolder for that step)
to redo the work."""
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


def frame_key(frame):
    """Fingerprint of the content of a data frame."""
    return hashlib.sha256(frame.to_csv().encode()).hexdigest()


def file_key(path):
    """Fingerprint of the content of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(*parts):
    """Fingerprint of the inputs of a unit of work (JSON-serializable parts)."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stamp(cfg, unit):
    return cfg["work_dir"] / "done" / f"{unit}.json"


def saved(cfg, unit):
    """Stamp of a finished unit (fingerprint, duration, end time), None if it has not finished."""
    try:
        return json.loads(stamp(cfg, unit).read_text())
    except (OSError, ValueError):
        return None


def done(cfg, unit, fingerprint, *files):
    """True when `unit` finished with the same inputs and its files still exist."""
    previous = saved(cfg, unit)
    return bool(previous) and previous.get("key") == fingerprint and all(Path(f).exists() for f in files)


def mark(cfg, unit, fingerprint, start):
    """Stamps `unit` as finished (started at time `start`) and prints one progress line."""
    seconds = time.time() - start
    path = stamp(cfg, unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic(path) as tmp:
        tmp.write_text(json.dumps({"key": fingerprint, "seconds": round(seconds),
                                   "finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"      {unit} done ({seconds:.0f}s)", flush=True)


def kept(n, what):
    if n:
        print(f"      {what}: {n} finished run{'s' if n > 1 else ''} kept", flush=True)


@contextmanager
def atomic(path):
    """Temporary path next to `path`, renamed to `path` only when the block completes."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.partial")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
