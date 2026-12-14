"""Assemble the offline Qwen blend with the existing encoder inference cells."""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    encoders = (ROOT / "kaggle-checkpoints/inference.py").read_text()
    topics = (ROOT / "topic_groups.py").read_text()
    qwen = (ROOT / "kaggle-qwen/qwen.py").read_text()
    notebook = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code) for code in (
            encoders.split('if __name__ == "__main__":')[0], topics, qwen, "run_qwen_blend()",
        )],
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    for index, cell in enumerate(notebook.cells):
        cell.id = f"blend-{index}"
    nbformat.validate(notebook)
    nbformat.write(notebook, ROOT / "kaggle-qwen/qwen-blend.ipynb")
