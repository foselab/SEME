# Example: METABRIC

This folder is an **implementation of the pipeline already made for one dataset**, METABRIC (breast cancer, public). 

It contains **ad-hoc changes for METABRIC**, so it is not the starting point for another dataset: for
your data use the package in the root folder, and this folder as a model.[main README](../../README.md).

## Input: already sanitized

As in the package, **the pipeline expects a dataset that is already sanitized** and does not clean it. For METABRIC the
sanitization is done beforehand by the two scripts, which only work on these tables:

- `prepare_metabric.py` joins the patient and sample tables, keeps the 1980 patients of the cohort of Curtis et al.
  2012, removes identifiers, constant and duplicated columns, and leaves the missing values empty;
- `add_npi_group.py` adds the target `NPI_GROUP`, the three groups of the Nottingham Prognostic Index (Good ≤ 3.4 <
  Moderate ≤ 5.4 < Poor).

The data are not included. They come from the study
[brca_metabric](https://www.cbioportal.org/study/summary?id=brca_metabric) of cBioPortal, under the
[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) licence; cite Curtis et al. (Nature 2012), Pereira et al.
(Nat Commun 2016) and Rueda et al. (Nature 2019). The commands below download the version used in the paper and check
it.

## Run

```bash
cd examples/METABRIC

# 1. environment
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./setup.sh 

# 2. input
mkdir -p raw
url=https://media.githubusercontent.com/media/cBioPortal/datahub/9b965f24060360bafdb7fcb745e56099a00c668b/public/brca_metabric
curl -fL -o raw/data_clinical_patient.txt $url/data_clinical_patient.txt
curl -fL -o raw/data_clinical_sample.txt $url/data_clinical_sample.txt
sha256sum -c <<'EOF'
2a6bbadc6e4b2b07c0505559d438da959fc5c9aba55c7194abc394e2d6454995  raw/data_clinical_patient.txt
9a2291e065e2a0a5337b4eaeb09836e70b1bc3e1ed17714a013b53515697e6dc  raw/data_clinical_sample.txt
EOF
python prepare_metabric.py raw .
python add_npi_group.py         # Good 680, Moderate 1101, Poor 199

# 3. pipeline
python main.py                  
python main.py --security       # also the security analysis
python main.py --security --plot   # configuration of the paper: also its figures, in plots/
python -m src.clinical          # only the clinical analyses, on the synthetic data already in runs/
python -m src.plots             # only the figures, from the values already in runs/
```
