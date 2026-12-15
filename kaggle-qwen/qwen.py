"""Inference for Nishant Dahal's Qwen3-8B attribution checkpoint."""

import json

from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModel


@torch.inference_mode()
def merge_adapter(model, adapter):
    config = json.loads((adapter / "adapter_config.json").read_text())
    weights = load_file(str(adapter / "adapter_model.safetensors"))
    scale = config["lora_alpha"] / config["r"]
    for name, a in weights.items():
        if ".lora_A." not in name:
            continue
        target = name.split(".lora_A.")[0]
        linear = model.get_submodule(target[target.index("layers."):])
        b = weights[name.replace(".lora_A.", ".lora_B.")]
        device = linear.weight.device
        delta = b.to(device, torch.float32) @ a.to(device, torch.float32)
        linear.weight.add_((delta * scale).to(linear.weight.dtype))


@torch.inference_mode()
def qwen_probabilities(mount, passages, labels):
    (checkpoint,) = [path.parent for path in mount.rglob("meta.json")
                     if path.parent.name == "lora8b_v1"]
    (base,) = [path.parent for path in (mount / "models").rglob("config.json")
               if path.parent.name == "1"
               and "qwen-3" in path.parts and "8b-base" in path.parts]
    metadata = json.loads((checkpoint / "meta.json").read_text())
    settings = metadata["cfg"]
    names = metadata["labels"]
    if sorted(names) != labels:
        raise ValueError("The Qwen checkpoint has an unexpected label map")
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    config.num_hidden_layers = settings["keep"]
    config.use_cache = False
    if getattr(config, "layer_types", None) is not None:
        config.layer_types = config.layer_types[:settings["keep"]]
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model = AutoModel.from_pretrained(
        base, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=dtype, device_map={"": 0},
    ).eval()
    model.norm = nn.Identity()
    merge_adapter(model, checkpoint / "adapter")

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = tokenizer(passages, add_special_tokens=False, truncation=True,
                        max_length=settings["max_len"])["input_ids"]
    eos = settings.get("eos_id", tokenizer.eos_token_id)
    ids = [row + [eos] for row in encoded]
    order = np.argsort([len(row) for row in ids], kind="stable")

    head = load_file(str(checkpoint / "heads.safetensors"), device="cuda:0")
    layers = settings["layers"]
    norms = nn.ModuleList([nn.LayerNorm(config.hidden_size) for _ in layers]).to("cuda")
    norms.load_state_dict({key.removeprefix("norms."): value for key, value in head.items()
                           if key.startswith("norms.")})
    columns = [names.index(label) for label in labels]
    probabilities = np.empty((len(ids), len(labels)), dtype=np.float32)
    projections = np.empty_like(probabilities)
    for start in range(0, len(ids), 8):
        rows = order[start:start + 8]
        batch = tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt").to("cuda")
        hidden = model(**batch, output_hidden_states=True, use_cache=False).hidden_states
        mask = batch.attention_mask.unsqueeze(-1).float()
        mask[:, 0] = 0
        count = mask.sum(dim=1).clamp_min(1)
        pooled = torch.cat([norm((hidden[layer].float() * mask).sum(dim=1) / count)
                            for layer, norm in zip(layers, norms)], dim=1)
        logits = nn.functional.linear(pooled, head["plain.weight"].float(), head["plain.bias"].float())
        projected = nn.functional.linear(pooled, head["centered.weight"].float())
        projections[rows] = projected.cpu().numpy()[:, columns]
        probabilities[rows] = logits.softmax(dim=1).cpu().numpy()[:, columns]
        if start % 512 == 0:
            print(f"Qwen scored {start + len(rows)}/{len(ids)}", flush=True)
    groups = topic_groups(passages)
    print(f"Topic groups: {len(groups)}, passages: {sum(map(len, groups))}", flush=True)
    bias = head["centered.bias"].float().cpu().numpy()[columns]
    return blend_topics(probabilities, projections, bias, groups)


def run_qwen_blend():
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU is required")
    mount = Path("/kaggle/input")
    (encoders,) = [path.parent.parent for path in mount.rglob("model.safetensors")
                   if path.parent.name == "modernbert" and "ntl-two-stage-encoders" in path.parts]
    labels = sorted(pd.read_csv(DATA / "train.csv", usecols=["model"]).model.unique())
    test = pd.read_csv(DATA / "test.csv", dtype={"id": str})
    if len(labels) != 18 or test.empty or test.id.duplicated().any() or test[["id", "text"]].isna().any().any():
        raise ValueError("Unexpected competition rows")
    passages = test.text.tolist()
    scores = qwen_probabilities(mount, passages, labels)
    components = {"qwen": scores.copy()}
    gc.collect()
    torch.cuda.empty_cache()
    scores *= 0.60
    for name in CHECKPOINTS:
        components[name] = checkpoint_probabilities(encoders / name, passages, labels)
        scores += 0.20 * components[name]
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(OUTPUT.parent / "component_probabilities.npz",
                        ids=test.id.to_numpy(dtype=str), labels=np.asarray(labels), **components)
    if not np.isfinite(scores).all():
        raise ValueError("The ensemble produced non-finite probabilities")
    pd.DataFrame({"id": test.id, "model": np.asarray(labels)[scores.argmax(axis=1)]}).to_parquet(
        OUTPUT, index=False,
    )
    print(f"Wrote {len(test)} rows to {OUTPUT}", flush=True)
