"""Train an encoder on one prompt-disjoint fold and compare on identical rows."""

import random

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SEED = 20261214
BACKBONE = "FacebookAI/roberta-base"


def encoder_pilot(train, external, output_dir):
    if not torch.cuda.is_available():
        raise RuntimeError("This pilot requires a Kaggle GPU accelerator")
    random.seed(SEED)
    torch.manual_seed(SEED)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261213)
    fit_rows, val_rows = next(splitter.split(train.text, train.model, train.prompt_id))
    fit, val = train.iloc[fit_rows], train.iloc[val_rows]
    baseline = fit_predict(fit, val)["model"]
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE, token=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        BACKBONE, token=False, use_safetensors=True, num_labels=len(LABELS)
    ).to("cuda")
    label_ids = {label: i for i, label in enumerate(LABELS)}

    def batches(frame, shuffle=False):
        def collate(examples):
            texts, labels = zip(*examples)
            inputs = tokenizer(list(texts), padding=True, truncation=True, max_length=256,
                               return_tensors="pt")
            return inputs.to("cuda"), torch.tensor(labels, device="cuda")
        return DataLoader(list(zip(frame.text, frame.model.map(label_ids))), batch_size=16,
                          shuffle=shuffle, collate_fn=collate)

    def train_stage(frame, lr):
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scaler = torch.amp.GradScaler("cuda")
        for step, (inputs, labels) in enumerate(batches(frame, shuffle=True), 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**inputs, labels=labels).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if step % 50 == 0:
                print(f"step={step} loss={loss.item():.4f}", flush=True)

    print(f"External stage: {len(external)} passages", flush=True)
    train_stage(external, 3e-5)
    print(f"Official stage: {len(fit)} passages", flush=True)
    train_stage(fit, 2e-5)
    model.eval()
    predictions = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for inputs, _ in batches(val):
            predictions.extend(LABELS[i] for i in model(**inputs).logits.argmax(dim=1).tolist())
    report = {
        "model": BACKBONE,
        "fold": 0,
        "validation_rows": len(val),
        "baseline": balanced_accuracy_score(val.model, baseline),
        "encoder": balanced_accuracy_score(val.model, predictions),
    }
    print(json.dumps(report, indent=2))
    (output_dir / "encoder_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
