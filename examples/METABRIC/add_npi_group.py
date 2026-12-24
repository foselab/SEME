"""Adds NPI_GROUP, the three prognostic groups of the Nottingham Prognostic Index, to the input of the replication
package: a categorical column right after NPI in data/dataset.csv and its type in columns.yaml. NPI_GROUP, an ordinal
risk class with three levels, is the target of config.yaml.

    Good      NPI <= 3.4
    Moderate  3.4 < NPI <= 5.4
    Poor      NPI > 5.4
    (empty)   NPI missing

Run it after prepare_metabric.py, which writes both files without the column. Running it again recomputes the column.
Standard library only, so the other cells of the CSV are copied unchanged.

    python add_npi_group.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE, COLUMN = "NPI", "NPI_GROUP"
GROUPS = [("Good", 3.4), ("Moderate", 5.4), ("Poor", float("inf"))]   # (label, upper bound included)


def npi_group(value):
    if value.strip() == "":
        return ""
    npi = float(value)
    return next(label for label, upper in GROUPS if npi <= upper)


def main():
    path = ROOT / "data" / "dataset.csv"
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    header = [c for c in rows[0] if c != COLUMN]
    keep = [i for i, c in enumerate(rows[0]) if c != COLUMN]
    source, at = header.index(SOURCE), header.index(SOURCE) + 1
    out = [header[:at] + [COLUMN] + header[at:]]
    for r in rows[1:]:
        r = [r[i] for i in keep]
        out.append(r[:at] + [npi_group(r[source])] + r[at:])
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(out)

    types = ROOT / "columns.yaml"
    lines = [line for line in types.read_text().splitlines() if not line.startswith(f"{COLUMN}:")]
    line = next(i for i, text in enumerate(lines) if text.startswith(f"{SOURCE}:")) + 1
    types.write_text("\n".join(lines[:line] + [f"{COLUMN}: categorical"] + lines[line:]) + "\n")

    counts = {label: sum(r[at] == label for r in out[1:]) for label, _ in GROUPS}
    counts["missing"] = sum(r[at] == "" for r in out[1:])
    print(f"{COLUMN} added to {path} and {types}: " + ", ".join(f"{k} {v}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
