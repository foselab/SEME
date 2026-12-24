# Replication package

The package trains five generators of synthetic tabular data on a dataset, samples synthetic data from each of them and
compares it with the real data. It is not tied to one dataset: you provide a CSV that is **already sanitized**, the type
of its columns and a target column. [examples/METABRIC](examples/METABRIC) is a complete application to a public
dataset, with the changes made for it.

- **Generators**: TVAE (`ctgan`), TabSyn ([official repository](https://github.com/amazon-science/tabsyn), patched),
  CTGAN, CopulaGAN and GaussianCopula (SDV).
- **Statistics** (always): distance between real and synthetic data, for the correlations and for every column.
- **Security** (`--security`): membership inference attacks, privacy and utility metrics on 30 train/holdout splits,
  with the official [Synthetic-Data-Privacy](https://github.com/giacomofantino/Synthetic-Data-Privacy) code, for the
  five generators and the MixUp reference.

| Path | Content |
|---|---|
| `main.py`, `src/` | the pipeline, one module per step |
| `config.yaml` | target column and settings; `target` is **to be filled in** |
| `columns.yaml` | type of every column of the dataset, **to be filled in** |
| `make_columns.py` | writes a first version of `columns.yaml` from the dataset |
| `data/` | the input, `data/dataset.csv` (not included) |
| `setup.sh`, `patches/`, `external/` | download of the two external repositories and the changes applied to them |
| `examples/METABRIC/` | example: the pipeline applied to METABRIC |

## Quick start

```bash
# 1. environment: Linux, Python 3.13, NVIDIA GPU with a CUDA 12.6 driver 
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./setup.sh 

# 2. input, already sanitized (see "Dataset")
cp /path/to/sanitized.csv data/dataset.csv

# 3. description of the input
python make_columns.py            # first version of columns.yaml: check every type by hand

# 4. run
python main.py
```

Before training, the pipeline checks that the dataset, `columns.yaml` and `target` fit together, and names what to fix.
Use one copy of the package per dataset: `runs/` and `external/` hold the models of the last one.

## Dataset

**The input must already be sanitized: the pipeline does not clean it.** The generators learn the file as it is, and
reuse the values of the categorical columns as they are.
`data/dataset.csv` must have:

- commas as separators, a header row, one row per patient (or record), the point as decimal mark;
- no identifiers, free text or dates (turn a date into a number, such as the days from diagnosis);
- no duplicated rows, constant columns or almost empty columns;
- one spelling per category (`yes`, `Yes` and `YES` are three categories);
- only numbers in the numerical columns, without units or signs such as `<5`;
- empty cells for the missing values. `NA`, `N/A`, `NaN`, `None` and `null` are read as missing too: do not use them as
  names of a category;
- at least two numerical columns (TabSyn needs one, the correlation error two) and a categorical target, preferably
  complete and with at least 3 rows per class;
- no `[`, `]` or `<` in the column names, which XGBoost does not accept.

Missing values may stay in the dataset. In a categorical column they become the category `MISSING`. In a numerical
column they are filled with the training median and marked in an additional column, `<column>_missing`, from which the
gaps are put back in the synthetic data.

## `columns.yaml`

One line per column of the CSV, with its type:

```yaml
age: numerical
tumor_grade: categorical
```

The file is shipped empty, with the instructions in its comments. `python make_columns.py` fills it in: text columns and
integer columns with at most 10 distinct values become categorical, the others numerical.

## `config.yaml`

Only `target` has to be set. The other values are the ones used in the paper.

| Key | Meaning |
|---|---|
| `seed` | global seed (default split, training and sampling) |
| `target` | categorical column used as TabSyn target, split stratification and utility label |
| `train_size` | training fraction of the default split |
| `n_samples` | rows of each default synthetic dataset |
| `tvae` | arguments of `ctgan.TVAE` |
| `tabsyn` | `vae_epochs`, `diff_epochs` |
| `ctgan`, `copulagan`, `gaussiancopula` | arguments of the SDV synthesizers |
| `security` | security analysis: splits trained at the same time (`workers`), train fraction, attacked and DOMIAS reference fractions, split seeds |

## Usage

```bash
python main.py                  # trains the 5 generators, generates their data, prints the statistics
python main.py --security       # configuration of the paper: also the security analysis, 30 more models per generator
python main.py --security-only  # only the security analysis
python -m src.stats             # only the statistics, on the synthetic data already in runs/
```

### Stop and resume

Stop the pipeline with Ctrl+C or `kill <pid>` and run the same command again: it keeps the finished work and loses at most the models that were training. 

## Results
The pipeline prints one line per finished step and the table of each analysis:

```
[1/11] train TVAE done (…s)
[2/11] generate TVAE done (…s)
…
[11/11] stats done (…s)

                  Frob     MAE    RMSE    Mean  Median   Score
TVAE               …
TabSyn             …
CTGAN              …
CopulaGAN          …
GaussianCopula     …
```
