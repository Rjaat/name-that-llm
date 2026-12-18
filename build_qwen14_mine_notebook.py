"""Build the merged kernel: Qwen14B 0.605 blend + local DeBERTA ensemble.

Cells: [public-encoder functions, topic groups, qwen14 scoring,
local-ensemble functions (my_ prefix), merged blend runner].

The merged blend weights (W_QWEN/W_MODERNBERT/W_DESKLIB/W_MINE) live at the
top of the final cell and are the experiment variables — change one per
submission and compare public LB deltas against the 0.605 control.
"""
import json
from pathlib import Path

import nbformat

from build_qwen_notebook import ROOT

encoders = (ROOT / "kaggle-checkpoints/inference.py").read_text().split('if __name__ == "__main__":')[0]
topic_groups_src = (ROOT / "topic_groups.py").read_text()

qwen = (ROOT / "kaggle-qwen/qwen.py").read_text()
qwen = qwen.replace('"lora8b_v1"', '"lora14b_v1"').replace('"8b-base"', '"14b-base"')
qwen = qwen.replace('device_map={"": 0}', 'device_map="auto", max_memory={0: "13GiB", 1: "13GiB"}')
qwen = qwen.replace('range(0, len(ids), 8)', 'range(0, len(ids), 4)').replace('order[start:start + 8]', 'order[start:start + 4]')
qwen = qwen.replace('hidden[layer].float()', 'hidden[layer].to("cuda:0").float()')

mine = (ROOT / "kaggle-myencoder" / "inference.py").read_text().split('if __name__ == "__main__":')[0]
for old, new in [
    ("def checkpoint_probabilities(", "def my_checkpoint_probabilities("),
    ("checkpoint_probabilities(f, passages, labels)", "my_checkpoint_probabilities(f, passages, labels)"),
    # order-safe: prefix the call-site pattern so the def rename can never
    # cascade into it (previous "def load_model(" + "load_model(path)" pair
    # produced "def my_my_load_model" because str.replace hits both lines)
    ("model = load_model(path)", "model = my_load_model(path)"),
    ("def load_model(", "def my_load_model("),
    ("def find_dataset_root()", "def my_find_dataset_root()"),
    ("def run_probabilities(", "def my_run_probabilities("),
    ("def tfidf_probabilities(", "def my_tfidf_probabilities("),
    ("def sinkhorn(", "def my_sinkhorn("),
]:
    if old not in mine:
        raise SystemExit(f"rename target missing in kaggle-myencoder/inference.py: {old}")
    mine = mine.replace(old, new)

blend = '''
# ---- merged blend: experiment variables live here ----
W_QWEN, W_MODERNBERT, W_DESKLIB, W_MINE = 0.55, 0.15, 0.15, 0.15
OUTER_SINKHORN = 0  # set >0 to balance the final mix too (second variable)


def run_merged_blend():
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required")
    mount = Path("/kaggle/input")
    (encoders,) = [path.parent.parent for path in mount.rglob("model.safetensors")
                   if path.parent.name == "modernbert" and "ntl-two-stage-encoders" in path.parts]
    train = pd.read_csv(DATA / "train.csv")
    labels = sorted(train.model.unique())
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    if len(labels) != 18 or test.empty or test.id.duplicated().any() or test[["id", "text"]].isna().any().any():
        raise ValueError("Unexpected competition rows")
    passages = test.text.tolist()

    components = {}
    scores = qwen_probabilities(mount, passages, labels)
    components["qwen"] = scores.copy()
    scores = scores * W_QWEN
    gc.collect()
    torch.cuda.empty_cache()
    for name in CHECKPOINTS:
        p = checkpoint_probabilities(encoders / name, passages, labels)
        components[name] = p
        scores += (W_MODERNBERT if name == "modernbert" else W_DESKLIB) * p
        gc.collect()
        torch.cuda.empty_cache()

    root, meta = my_find_dataset_root()
    runs = meta.get("runs", {})
    if not runs:
        raise RuntimeError("Fold dataset meta.json missing 'runs'")
    tfidf_w = float(meta.get("tfidf_weight", 0.8))
    mine_scores = np.zeros((len(test), len(labels)))
    for run, weight in runs.items():
        mine_scores += float(weight) * my_run_probabilities(root, run, passages, labels)
    mine_scores += tfidf_w * my_tfidf_probabilities(
        train.text.tolist(), train.model.tolist(), passages, labels)
    total = sum(float(w) for w in runs.values()) + tfidf_w
    if abs(total - 1.0) > 1e-6:
        mine_scores /= total
    mine_scores = my_sinkhorn(mine_scores, int(meta.get("sinkhorn_iters", 20)))
    components["mine"] = mine_scores
    scores += W_MINE * mine_scores

    if not np.isfinite(scores).all():
        raise ValueError("The ensemble produced non-finite probabilities")
    if OUTER_SINKHORN > 0:
        scores = my_sinkhorn(scores, OUTER_SINKHORN)
    np.savez_compressed(OUTPUT.parent / "component_probabilities.npz",
                        ids=test.id.to_numpy(dtype=str), labels=np.asarray(labels), **components)
    pd.DataFrame({"id": test.id, "model": np.asarray(labels)[scores.argmax(axis=1)]}).to_parquet(
        OUTPUT, index=False)
    print(f"Wrote {len(test)} rows to {OUTPUT}", flush=True)


run_merged_blend()
'''

out_dir = ROOT / "kaggle-qwen14-mine"
out_dir.mkdir(exist_ok=True)
notebook = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_code_cell(source, id=f"mrg-{i}")
    for i, source in enumerate([encoders, topic_groups_src, qwen, mine, blend])])
notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.validate(notebook)
nbformat.write(notebook, out_dir / "inference.ipynb")

metadata = json.loads((ROOT / "kaggle-qwen" / "kernel-metadata.json").read_text())
metadata.update(
    id="meraaz/name-that-llm-qwen14-local-merge",
    title="Name That LLM Qwen14 Local Merge",
    code_file="inference.ipynb",
    dataset_sources=["nuridudak/ntl-two-stage-encoders", "nishantdahal/ntl-two-stage-lora",
                     "meraaz/ntl-deberta-folds"],
    model_sources=["qwen-lm/qwen-3/Transformers/14b-base/1"],
)
(out_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(f"built {out_dir / 'inference.ipynb'} and kernel-metadata.json")
