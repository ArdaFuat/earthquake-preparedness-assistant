"""Build notebooks/finetune_qlora.ipynb.

The notebook embeds finetune/metrics.py so it runs stand-alone in Colab.
Re-run this script after changing metrics.py or the cells below.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS_SRC = (ROOT / "finetune" / "metrics.py").read_text(encoding="utf-8")

CELLS = [
("md", """# Earthquake Preparedness Assistant – QLoRA fine-tuning

Fine-tunes **Qwen2.5-1.5B-Instruct** with **QLoRA** to turn a household profile, its emergency-kit inventory and
retrieved FEMA guide excerpts into a personalised checklist in strict JSON with page citations.

Steps: install → load data → evaluate the **base** model on the held-out test set → train → evaluate the
**fine-tuned** model on the same test set → save adapter, metrics and loss curve.

**Colab:** Runtime → Change runtime type → **T4 GPU**, then Run all. Training takes about 15–25 minutes.

**Local GPU (repo venv):** `jupyter nbconvert --to notebook --execute --inplace notebooks/finetune_qlora.ipynb`.
Set `SMOKE=1` in the environment for a 2-minute pipeline check.

**Data:** upload `train.jsonl`, `val.jsonl`, `test.jsonl` from `data/finetune/` when the upload cell asks.
They are produced by `scripts/generate_ft_data.py --seed 42`."""),

("code", """# Works in Colab and locally (repo venv). In Colab, install the libraries first.
import sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "trl",
                    "bitsandbytes", "accelerate", "datasets", "matplotlib", "pandas"], check=True)"""),

("code", """import os, json, time, random, inspect
# transformers 5.x downloads optional hub kernels by default; turn that off for offline, reproducible runs
os.environ.setdefault("USE_HUB_KERNELS", "0")
import torch

# Repository root: "." in Colab or when run from the repo root, ".." when run from notebooks/
ROOT = ".." if os.path.exists("../data/finetune/train.jsonl") else "."
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_DIR = f"{ROOT}/data/finetune"
ADAPTER_DIR = f"{ROOT}/outputs/qwen2.5-1.5b-prep-lora"
RESULTS_DIR = f"{ROOT}/results"
SEED = 42
SMOKE = os.environ.get("SMOKE") == "1"   # quick pipeline check: tiny data, few steps

# LoRA / training hyperparameters (reported in the technical report)
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
EPOCHS, LR, BATCH, GRAD_ACC = 2, 2e-4, 1, 8
MAX_LEN = 3072            # longest example is ~2.1k tokens
MAX_NEW_TOKENS = 1280     # longest target is ~1k tokens
GEN_BATCH = 8
N_EVAL = 50               # held-out test examples; lower it for a quick run
if SMOKE:
    N_EVAL, RESULTS_DIR, ADAPTER_DIR = 2, f"{ROOT}/results/smoke", f"{ROOT}/outputs/smoke-lora"

# bf16 on Ampere+ GPUs (e.g. RTX 30/40), fp16 on T4
BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
DTYPE = torch.bfloat16 if BF16 else torch.float16

os.makedirs(DATA_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
random.seed(SEED); torch.manual_seed(SEED)

# Live progress file, read by scripts/live_monitor.py to watch the run from outside the notebook
PROGRESS_FILE = f"{RESULTS_DIR}/live_progress.json"
_progress = {"started": time.time(), "phase": "setup", "done": 0, "total": 0, "loss": [], "eval_loss": []}
def report(**kw):
    _progress.update(kw, updated=time.time())
    tmp = PROGRESS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_progress, f)
    os.replace(tmp, PROGRESS_FILE)
report(phase="setup")
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU – switch the runtime to T4",
      "| dtype:", DTYPE, "| smoke:", SMOKE)"""),

("code", """# Upload the dataset files if they are not already present
needed = ["train.jsonl", "val.jsonl", "test.jsonl"]
if not all(os.path.exists(f"{DATA_DIR}/{f}") for f in needed):
    from google.colab import files
    up = files.upload()
    for name, data in up.items():
        open(f"{DATA_DIR}/{os.path.basename(name)}", "wb").write(data)
print({f: sum(1 for _ in open(f"{DATA_DIR}/{f}", encoding="utf-8")) for f in needed})"""),

("md", "## Metrics\nSame code as `finetune/metrics.py` in the repository."),

("code", METRICS_SRC),

("code", """from datasets import Dataset

def load_split(name):
    rows = [json.loads(l) for l in open(f"{DATA_DIR}/{name}.jsonl", encoding="utf-8")]
    # conversational prompt-completion format: loss is computed on the completion only
    return Dataset.from_list([{"id": r["id"],
                               "prompt": r["messages"][:2],
                               "completion": [r["messages"][2]]} for r in rows])

train_ds, val_ds, test_ds = load_split("train"), load_split("val"), load_split("test")
test_ds = test_ds.select(range(min(N_EVAL, len(test_ds))))
if SMOKE:
    train_ds, val_ds = train_ds.select(range(16)), val_ds.select(range(4))
print(train_ds, val_ds, test_ds, sep="\\n")"""),

("code", """from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=DTYPE, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, dtype=DTYPE, device_map="auto")
print(f"Loaded {MODEL_ID}: {model.num_parameters()/1e9:.2f}B params (4-bit)")"""),

("code", """@torch.no_grad()
def generate_all(model, ds, batch_size=GEN_BATCH, phase="eval"):
    \"\"\"Greedy, batched generation. Returns predictions and per-example latency (s).\"\"\"
    model.eval(); model.config.use_cache = True
    tokenizer.padding_side = "left"
    preds, lat = [], []
    report(phase=phase, done=0, total=len(ds), phase_started=time.time())
    for i in range(0, len(ds), batch_size):
        batch = ds[i:i + batch_size]
        texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in batch["prompt"]]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        t0 = time.time()
        out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        dt = (time.time() - t0) / len(texts)
        for row in out:
            preds.append(tokenizer.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True))
            lat.append(dt)
        print(f"{min(i + batch_size, len(ds))}/{len(ds)}", end=" ")
        report(done=min(i + batch_size, len(ds)))
    print()
    return preds, lat

def evaluate(tag, model):
    preds, lat = generate_all(model, test_ds, phase=f"{tag}_eval")
    rows = []
    with open(f"{RESULTS_DIR}/{tag}_predictions.jsonl", "w", encoding="utf-8") as f:
        for ex, p, l in zip(test_ds, preds, lat):
            s = score_example(p, ex["completion"][0]["content"], ex["prompt"][1]["content"])
            s["latency_s"] = l
            rows.append(s)
            f.write(json.dumps({"id": ex["id"], "prediction": p, "scores": s}, ensure_ascii=False) + "\\n")
    agg = aggregate(rows)
    json.dump(agg, open(f"{RESULTS_DIR}/{tag}_metrics.json", "w"), indent=2)
    report(**{f"{tag}_metrics": agg})
    print(tag, json.dumps(agg, indent=2))
    return agg"""),

("md", "## 1. Base model on the held-out test set"),

("code", """base_metrics = evaluate("base", model)"""),

("md", "## 2. QLoRA training"),

("code", """from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

peft_config = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                         task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

cfg_kwargs = dict(output_dir=f"{ROOT}/outputs/checkpoints", num_train_epochs=EPOCHS, learning_rate=LR,
                  per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH,
                  gradient_accumulation_steps=GRAD_ACC, lr_scheduler_type="cosine",
                  logging_steps=5, eval_strategy="steps", eval_steps=25, save_strategy="no",
                  fp16=not BF16, bf16=BF16, gradient_checkpointing=True, report_to="none", seed=SEED)
if SMOKE:
    cfg_kwargs.update(max_steps=3, eval_steps=2, logging_steps=1)
# TRL renamed max_seq_length -> max_length; support both
params = inspect.signature(SFTConfig.__init__).parameters
cfg_kwargs["max_length" if "max_length" in params else "max_seq_length"] = MAX_LEN
# 5% warm-up: transformers 5.x takes a float warmup_steps (<1 = ratio); 4.x uses warmup_ratio
cfg_kwargs["warmup_ratio" if "warmup_ratio" in params else "warmup_steps"] = 0.05

from transformers import TrainerCallback

class LiveProgress(TrainerCallback):
    \"\"\"Writes step, loss and validation loss to PROGRESS_FILE for the live monitor.\"\"\"
    def on_train_begin(self, args, state, control, **kw):
        report(phase="training", done=0, total=state.max_steps, phase_started=time.time())
    def on_step_end(self, args, state, control, **kw):
        report(done=state.global_step)
    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        if "loss" in logs: _progress["loss"].append([state.global_step, logs["loss"]])
        if "eval_loss" in logs: _progress["eval_loss"].append([state.global_step, logs["eval_loss"]])
        report()

tokenizer.padding_side = "right"
trainer = SFTTrainer(model=model, args=SFTConfig(**cfg_kwargs), train_dataset=train_ds, eval_dataset=val_ds,
                     peft_config=peft_config, processing_class=tokenizer, callbacks=[LiveProgress()])
trainer.model.print_trainable_parameters()
t0 = time.time()
train_result = trainer.train()
print(f"Training time: {(time.time() - t0)/60:.1f} min")"""),

("code", """import matplotlib.pyplot as plt

hist = trainer.state.log_history
json.dump(hist, open(f"{RESULTS_DIR}/log_history.json", "w"), indent=2)
tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
plt.figure(figsize=(7, 4))
plt.plot(*zip(*tr), label="train loss")
if ev: plt.plot(*zip(*ev), marker="o", label="validation loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.title("QLoRA fine-tuning"); plt.legend(); plt.grid(alpha=.3)
plt.savefig(f"{RESULTS_DIR}/loss_curve.png", dpi=150, bbox_inches="tight"); plt.show()"""),

("code", """trainer.model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
print("Adapter saved to", ADAPTER_DIR)"""),

("md", "## 3. Fine-tuned model on the same held-out test set"),

("code", """ft_metrics = evaluate("finetuned", trainer.model)"""),

("code", """import pandas as pd

cmp = pd.DataFrame({"base": base_metrics, "fine-tuned": ft_metrics})
cmp["delta"] = cmp["fine-tuned"] - cmp["base"]
cmp.to_csv(f"{RESULTS_DIR}/comparison.csv")
report(phase="done")
cmp"""),

("code", """# One example side by side (for the report: successful and unsuccessful cases)
def show(i=0):
    b = [json.loads(l) for l in open(f"{RESULTS_DIR}/base_predictions.jsonl", encoding="utf-8")][i]
    f = [json.loads(l) for l in open(f"{RESULTS_DIR}/finetuned_predictions.jsonl", encoding="utf-8")][i]
    print("REFERENCE:\\n", test_ds[i]["completion"][0]["content"][:1500])
    print("\\nBASE:", b["scores"], "\\n", b["prediction"][:1500])
    print("\\nFINE-TUNED:", f["scores"], "\\n", f["prediction"][:1500])
show(0)"""),

("code", """# Colab only: download adapter + results (locally they are already in outputs/ and results/)
if IN_COLAB:
    import shutil
    os.makedirs("bundle", exist_ok=True)
    shutil.copytree(ADAPTER_DIR, "bundle/adapter", dirs_exist_ok=True)
    shutil.copytree(RESULTS_DIR, "bundle/results", dirs_exist_ok=True)
    shutil.make_archive("finetune_artifacts", "zip", "bundle")
    from google.colab import files
    files.download("finetune_artifacts.zip")"""),

("md", """## 4. (Optional) Merge and export to GGUF for Ollama

Run this in a **fresh session** (Runtime → Restart) to free GPU memory. It merges the adapter into the fp16 base
model and converts it to GGUF so the Streamlit app can serve it through Ollama."""),

("code", """# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", torch_dtype=torch.float16)
# merged = PeftModel.from_pretrained(base, "outputs/qwen2.5-1.5b-prep-lora").merge_and_unload()
# merged.save_pretrained("outputs/merged"); AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct").save_pretrained("outputs/merged")
# !git clone -q https://github.com/ggml-org/llama.cpp && pip install -q -r llama.cpp/requirements.txt
# !python llama.cpp/convert_hf_to_gguf.py outputs/merged --outfile outputs/prep-qwen1.5b-q8.gguf --outtype q8_0
# files.download("outputs/prep-qwen1.5b-q8.gguf")"""),
]


def to_lines(src: str) -> list[str]:
    lines = src.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


nb = {
    "cells": [
        ({"cell_type": "markdown", "metadata": {}, "source": to_lines(s)} if t == "md" else
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": to_lines(s)})
        for t, s in CELLS
    ],
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = ROOT / "notebooks" / "finetune_qlora.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out)
