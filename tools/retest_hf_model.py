"""Re-test the published model (mohenedbrk/tp4genai) on this PC.

It re-uses the exact data split, prompt, reward and evaluation code of the Kaggle notebook
(cells are read from the notebook and executed), then scores:
  * the base model  Qwen/Qwen2.5-0.5B-Instruct   (before RL)
  * the GRPO model  mohenedbrk/tp4genai         (after RL, downloaded from the Hugging Face Hub)
on the 100 validation and the 200 test questions.

Usage:  python tools/retest_hf_model.py <kaggle_notebook.ipynb> <output_dir>
"""
import json
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")          # no Triton kernels on Windows
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

NB_PATH, OUT_DIR = sys.argv[1], sys.argv[2]
HF_MODEL = "mohenedbrk/tp4genai"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- run the notebook's own setup / data / prompt / reward / evaluation cells ----
nb = json.load(open(NB_PATH, encoding="utf-8"))
g = {"__name__": "__retest__"}
for idx in (3, 5, 7, 9, 11, 13):
    src = "".join(nb["cells"][idx]["source"])
    src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
    exec(compile(src, f"cell_{idx}", "exec"), g)

torch, np, pd, plt = g["torch"], g["np"], g["pd"], g["plt"]
AutoModelForCausalLM = g["AutoModelForCausalLM"]
evaluate, LABELS = g["evaluate"], g["LABELS"]
val_msgs, val_gold = g["val_msgs"], g["val_gold_all"]
test_msgs, test_gold, test_df = g["test_msgs"], g["test_gold"], g["test_df"]
confusion_matrix = g["confusion_matrix"]


def score(model_id, name):
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
    val_res, _, _ = evaluate(model, val_msgs, val_gold, f"{name} / val")
    test_res, outs, preds = evaluate(model, test_msgs, test_gold, f"{name} / test")
    del model
    torch.cuda.empty_cache()
    return val_res, test_res, outs, preds


base_val, base_test, base_outs, base_preds = score(g["MODEL_ID"], "BASE")
grpo_val, grpo_test, grpo_outs, grpo_preds = score(HF_MODEL, "GRPO (HF)")

print("Base prediction distribution:", pd.Series(base_preds).value_counts(dropna=False).to_dict())
print("GRPO prediction distribution:", pd.Series(grpo_preds).value_counts(dropna=False).to_dict())

# ---- confusion matrices (same drawing code as the notebook) ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, preds, title in [(axes[0], base_preds, "Base model"), (axes[1], grpo_preds, "GRPO model")]:
    cm = confusion_matrix(test_gold, [p or "none" for p in preds], labels=list(LABELS) + ["none"])[:3]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(list(LABELS) + ["none"])
    ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, v, ha="center", va="center")
    ax.set_xlabel("predicted"); ax.set_ylabel("gold"); ax.set_title(f"{title} — test confusion matrix")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrices.png"), dpi=120)

# ---- per-class accuracy, all test outputs, summary ----
per_class = {}
for lab in LABELS:
    idx = [i for i, y in enumerate(test_gold) if y == lab]
    per_class[lab] = {
        "n": len(idx),
        "base_correct": sum(base_preds[i] == lab for i in idx),
        "grpo_correct": sum(grpo_preds[i] == lab for i in idx),
    }
pd.DataFrame({
    "question": test_df["question"], "gold": test_gold,
    "base_pred": base_preds, "grpo_pred": grpo_preds,
    "grpo_output": [o.strip() for o in grpo_outs],
}).to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False, encoding="utf-8")

summary = {
    "model": HF_MODEL,
    "hardware": torch.cuda.get_device_name(0),
    "base_val": base_val, "base_test": base_test,
    "grpo_val": grpo_val, "grpo_test": grpo_test,
    "per_class_test": per_class,
    "base_pred_distribution": {str(k): int(v) for k, v in pd.Series(base_preds).value_counts(dropna=False).items()},
    "grpo_pred_distribution": {str(k): int(v) for k, v in pd.Series(grpo_preds).value_counts(dropna=False).items()},
    "grpo_mean_output_words": float(np.mean([len(o.split()) for o in grpo_outs])),
    "base_mean_output_words": float(np.mean([len(o.split()) for o in base_outs])),
}
json.dump(summary, open(os.path.join(OUT_DIR, "retest_results.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(summary, indent=2))
