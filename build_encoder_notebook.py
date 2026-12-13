"""Bundle the local experiment sources into a Kaggle notebook."""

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


POOL_SUBMISSION = """
POOL_SHA256 = "3e3dd359e8e85dfbe3376550736d950155ca8b8e7b460230d371ebe74c7dd47c"


def run_pool_submission(data_dir, pool_path, output_dir):
    with pool_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != POOL_SHA256:
            raise ValueError("Public pool checksum differs from the validated experiment")
    train = pd.read_csv(data_dir / "train.csv", dtype={"id": str})
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    validate_frames(train, test)
    external, audit = sample_pool(pool_path, train, per_label=250)
    if len(external) != 4280 or set(external.model) != set(LABELS):
        raise ValueError("Public pool sample differs from the validated experiment")
    print(json.dumps(audit, indent=2))
    fit = pd.concat([train, external], ignore_index=True)
    submission = fit_predict(fit, test, variant="char-style", c_value=0.25)
    validate_submission(submission, test)
    output_path = output_dir / "submission.parquet"
    submission.to_parquet(output_path, index=False)
    print(f"Wrote {len(submission)} predictions to {output_path}")
"""

POOL_RUN = """
data_dir = Path("/kaggle/input/competitions/name-that-llm")
pool_files = list(Path("/kaggle/input").rglob("ntl_open_pool.parquet"))
if len(pool_files) != 1:
    raise RuntimeError(f"Expected exactly one attached public pool parquet, found {len(pool_files)}")
run_pool_submission(data_dir, pool_files[0], Path("/kaggle/working"))
"""


def build(output, pool_submission=False):
    root = Path(__file__).resolve().parent
    baseline = (root / "run_baseline.py").read_text().split('if __name__ == "__main__":')[0]
    pool = (root / "run_pool_experiment.py").read_text().split('if __name__ == "__main__":')[0]
    pool = pool.replace("from run_baseline import LABELS, grouped_cv\n", "")
    if pool_submission:
        runner = (POOL_SUBMISSION, POOL_RUN)
    else:
        runner = ((root / "run_encoder_pilot.py").read_text(), RUN)
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code) for code in (baseline, pool, *runner)],
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    nbformat.validate(notebook)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pool-submission", action="store_true")
    args = parser.parse_args()
    build(args.output, pool_submission=args.pool_submission)
