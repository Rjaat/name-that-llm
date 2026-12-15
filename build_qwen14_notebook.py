"""Build a separate 14B checkpoint benchmark with the same ensemble weights."""
import json
from pathlib import Path
import nbformat
from build_qwen_notebook import ROOT

encoders = (ROOT / "kaggle-checkpoints/inference.py").read_text().split('if __name__ == "__main__":')[0]
qwen = (ROOT / "kaggle-qwen/qwen.py").read_text()
qwen = qwen.replace('"lora8b_v1"', '"lora14b_v1"').replace('"8b-base"', '"14b-base"')
qwen = qwen.replace('device_map={"": 0}', 'device_map="auto", max_memory={0: "13GiB", 1: "13GiB"}')
qwen = qwen.replace('range(0, len(ids), 8)', 'range(0, len(ids), 4)').replace('order[start:start + 8]', 'order[start:start + 4]')
qwen = qwen.replace('hidden[layer].float()', 'hidden[layer].to("cuda:0").float()')
notebook = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_code_cell(source, id=f"q14-{i}")
    for i, source in enumerate([encoders, (ROOT / "topic_groups.py").read_text(), qwen, "run_qwen_blend()"])])
notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.validate(notebook)
nbformat.write(notebook, ROOT / "kaggle-qwen14/inference.ipynb")
metadata = json.loads((ROOT / "kaggle-qwen/kernel-metadata.json").read_text())
metadata.update(id="meraaz/name-that-llm-qwen14-benchmark", title="Name That LLM Qwen14 Benchmark",
                code_file="inference.ipynb",
                model_sources=["qwen-lm/qwen-3/Transformers/14b-base/1"])
(ROOT / "kaggle-qwen14/kernel-metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
