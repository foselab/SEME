"""Converts the METABRIC clinical tables of cBioPortal (brca_metabric) into the input of the replication package:
<package>/data/dataset.csv (comma-separated, one row per patient, empty cells for missing values) and
<package>/columns.yaml (type of every column).

    python prepare_metabric.py <dir with data_clinical_patient.txt and data_clinical_sample.txt> <package dir>

Only the patients of the Curtis et al. 2012 cohort (EGA study EGAS00000000083: discovery + validation sets) are
kept, i.e. those with an integrative cluster; the other ~530 patients of the 2016 targeted-sequencing extension
lack most clinical variables. Identifiers, constant and duplicated columns are dropped. Standard library only.
"""
import csv
import sys
from pathlib import Path

DROP = {
    "PATIENT_ID", "SAMPLE_ID",                  # identifiers
    "SEX", "CANCER_TYPE", "SAMPLE_TYPE",        # constant
    "ONCOTREE_CODE",                            # same information as CANCER_TYPE_DETAILED
    "ER_IHC",                                   # ER by IHC, kept as ER_STATUS
    "COHORT",                                   # recruitment centre, administrative
}
NUMERICAL = {"LYMPH_NODES_EXAMINED_POSITIVE", "NPI", "AGE_AT_DIAGNOSIS", "OS_MONTHS", "RFS_MONTHS", "TUMOR_SIZE",
             "TMB_NONSYNONYMOUS"}
MISSING = {"", "NA", "[Not Available]"}


def read(path):
    rows = [r for r in csv.reader(path.open(newline=""), delimiter="\t") if r and not r[0].startswith("#")]
    header = rows[0]
    return {r[0]: dict(zip(header, (v.strip() for v in r))) for r in rows[1:]}


def main(src, package):
    src, package = Path(src), Path(package)
    patients, samples = read(src / "data_clinical_patient.txt"), read(src / "data_clinical_sample.txt")
    merged = [{**patients[pid], **samples[pid]} for pid in patients if pid in samples]
    merged = [r for r in merged if r.get("INTCLUST", "") not in MISSING]
    columns = [c for c in merged[0] if c not in DROP]
    for c in columns:
        if c in NUMERICAL:
            for r in merged:
                if r[c] not in MISSING:
                    float(r[c])  # fails loudly if a numerical column holds text

    (package / "data").mkdir(parents=True, exist_ok=True)
    with (package / "data" / "dataset.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows([["" if r[c] in MISSING else r[c] for c in columns] for r in merged])
    (package / "columns.yaml").write_text(
        "# METABRIC clinical data (cBioPortal brca_metabric), written by prepare_metabric.py\n"
        + "".join(f"{c}: {'numerical' if c in NUMERICAL else 'categorical'}\n" for c in columns))

    print(f"{len(merged)} patients, {len(columns)} columns -> {package / 'data' / 'dataset.csv'}")
    for c in columns:
        miss = sum(r[c] in MISSING for r in merged) / len(merged)
        kind = "numerical" if c in NUMERICAL else f"categorical ({len({r[c] for r in merged} - MISSING)} classes)"
        print(f"  {c:30s} {kind:28s} missing {miss:5.1%}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
