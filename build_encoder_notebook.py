"""Bundle local experiment sources into a private Kaggle training notebook."""

import argparse
from pathlib import Path

import nbformat

RUN = """
root = Path("/kaggle/input")
train_files = [path for path in root.rglob("train.csv") if path.parent.name == "name-that-llm"]
pool_files = list(root.rglob("ntl_open_pool.parquet"))
if len(train_files) != 1 or len(pool_files) != 1:
    raise RuntimeError(f"Expected one official train CSV and one pool parquet: {train_files}, {pool_files}")
train = pd.read_csv(train_files[0])
external, audit = sample_pool(pool_files[0], train, 250)
print(json.dumps(audit, indent=2))
encoder_pilot(train, external, Path("/kaggle/working"))
"""


def build(output):
    root = Path(__file__).resolve().parent
    baseline = (root / "run_baseline.py").read_text().split('if __name__ == "__main__":')[0]
    pool = (root / "run_pool_experiment.py").read_text().split('if __name__ == "__main__":')[0]
    pool = pool.replace("from run_baseline import LABELS, grouped_cv\n", "")
    encoder = (root / "run_encoder_pilot.py").read_text()
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code) for code in (baseline, pool, encoder, RUN)],
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    nbformat.validate(notebook)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
