# 🩺 PubMedQA yes/no/maybe: a small LLM trained with reinforcement learning (GRPO)

Lab 04 · GenAI ING5 · University Kasdi Merbah – Ouargla (2026/2027)

**Group:** Mohened Gobbi · Gouas Mohemd El Hadi

![The web app answering a question](results/app_screenshot.jpg)

## The task
Option 2 (Healthcare). The model reads a medical research **question** and its **context** (the abstract), then
answers **yes**, **no** or **maybe** with a short justification.

* Dataset: [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled` (1,000 expert-labelled
  questions), stratified split **train 700 / validation 100 / test 200** (seed 42)
* Base model: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (r = 16)
* RL algorithm: GRPO (Hugging Face TRL). Reward = **1 if the final answer is correct, 0 otherwise**
* Trained model (public): **https://huggingface.co/mohenedbrk/tp4genai**
* Training hardware: Kaggle, NVIDIA T4 GPU (fp16)

## Results (test set, n = 200, evaluated once)
| Metric | Base model (before RL) | GRPO model (after RL) |
|---|---|---|
| Accuracy (= mean reward) | 0.545 | **0.630** |
| Macro-F1 (yes / no / maybe) | 0.302 | **0.439** |
| Answer-format rate (a yes/no/maybe was found) | 0.94 | **1.00** |

These are the numbers from the Kaggle run (also written on the model card). We re-tested the published model
on our own PC (RTX 3050 Laptop GPU) with the same split, prompt and evaluation code, and got exactly the same
accuracy and macro-F1. Details are in [`results/retest_results.json`](results/retest_results.json).

![Confusion matrices](results/confusion_matrices.png)

**What changed, class by class** (correct answers / questions in the test set):

| Gold answer | Base model | GRPO model |
|---|---|---|
| yes (111) | 101 | 79 |
| no (67) | 8 | **47** |
| maybe (22) | 0 | 0 |
| **Total (200)** | **109** | **126** |

The base model answers "yes" to almost everything (179 of 200 answers). After GRPO it answers "yes" 114 times
and "no" 86 times, so it now finds most of the "no" questions (8 → 47) at the cost of some "yes" questions
(101 → 79). It never answers "maybe", which is the rarest class (11 % of the data): of the 22 "maybe" questions it
answers "yes" to 15 and "no" to 7.

Validation set (100 questions, used to choose the settings): base 0.580 → GRPO 0.730 accuracy.

### Hyper-parameters
Best setting, used for the final 200-step run:
`learning_rate = 5e-5`, `num_generations = 8`, `beta = 0.04`, `temperature = 0.9`, `lora_r = 16`,
batch 8 × 2 gradient accumulation = 16 sampled answers per update.

### Experiment log (one hyper-parameter changed per run, 60 steps each, validation set of 100 questions)
Base model on the validation set: accuracy 0.58, macro-F1 0.313.

| Run | Change from the best setting so far | Val accuracy | Val macro-F1 | Train reward (last 10 steps) | Minutes (T4) | Kept? |
|---|---|---|---|---|---|---|
| 1 | baseline: lr 2e-5, G = 4, beta 0.04, temperature 0.9, r = 16 | 0.69 | 0.470 | 0.650 | 14.1 | ✅ |
| 2 | `learning_rate` 2e-5 → 5e-5 | 0.71 | 0.484 | 0.637 | 12.8 | ✅ |
| 3 | `num_generations` 4 → 8 | **0.73** | **0.496** | 0.550 | 14.1 | ✅ |
| 4 | `beta` 0.04 → 0.0 | 0.58 | 0.310 | 0.438 | 5.0 | ❌ |
| 5 | `temperature` 0.9 → 1.1 | 0.55 | 0.237 | 0.400 | 14.1 | ❌ |

A change is kept only if the validation accuracy goes up. Without the KL penalty (run 4) the answers became very
short (that run's validation took 6 s instead of about a minute) and the score fell back to the base model's level.
With more randomness (run 5) the model drifted towards answering "yes", with a macro-F1 close to that of always
answering "yes" (≈ 0.24). The training reward is not comparable between runs: it is measured on only 2 to 4
questions per step, and runs with G = 8 see different questions per step than runs with G = 4.

![Experiments](results/experiments.png)

**Final run** (best setting, 200 steps, 45 minutes on the T4): validation accuracy 0.730, macro-F1 0.508. That is the
same accuracy as run 3 after 60 steps, so the longer training mainly helped the macro-F1 a little.

![Final run: reward, KL and answer length](results/final_reward_curve.png)

The KL to the original model stays small (mostly under 0.1), so the trained model did not drift far from Qwen.
The average answer length went from about 40 tokens at the start to 60–90 tokens.

## 5 examples from the test set (3 correct, 2 failures)
| # | Question | Gold | Base | GRPO | Result |
|---|---|---|---|---|---|
| 1 | Does frozen section alter surgical management of multinodular thyroid disease? | no | no | no | ✅ |
| 2 | Does viral co-infection influence the severity of acute respiratory infection in children? | no | yes | no | ✅ fixed by RL |
| 3 | Is the holmium:YAG laser the best intracorporeal lithotripter for the ureter? | yes | (none) | yes | ✅ |
| 4 | Are head and neck specific quality of life measures necessary? | yes | yes | no | ❌ failure |
| 5 | Residual fundus or neofundus after laparoscopic sleeve gastrectomy: is fundectomy safe and effective as revision surgery? | maybe | yes | yes | ❌ failure |

**Example 2** (base said "yes", GRPO correctly says "no")
> Answer: No
>
> The evidence suggests that viral co-infection does not significantly influence the severity of acute
> respiratory infections in children. While bacterial superinfection can increase severity, it is not consistently
> correlated with other factors such as clinical score, respiratory support requirements, or hospital length of stay. […]

**Example 4** (failure: the model over-corrects towards "no")
> Answer: no
>
> The evidence suggests that while head and neck-specific health status domains may be relevant for
> assessing overall quality of life, they do not necessarily reflect the unique aspects of head and neck cancer
> patients as comprehensively as general QOL measures.

**Example 5** (failure: a "maybe" question; the model never answers "maybe")
> Answer: yes
>
> The study found that 5 out of 9 patients in Group B required revision surgery due to residual
> fundus/neofundus development, which indicates that fundectomy is indeed safe and effective as a revision surgery
> option for patients with residual fundus/neofundus.

All 200 test answers are in [`results/test_predictions.csv`](results/test_predictions.csv).

## Demo
* 🎥 Demo video (57 s): [demo/lab04_demo.mp4](demo/lab04_demo.mp4)  
  It shows the model on Hugging Face, the web app answering two real test questions, the results and this repository.

## How to run the app
```bash
git clone https://github.com/MohanedGobbi/tpgenai4.git
cd tpgenai4
pip install -r requirements.txt
python app.py        # downloads mohenedbrk/tp4genai once, then open http://127.0.0.1:7860
```
* `GRADIO_SHARE=1 python app.py` also gives a temporary public link.
* `MODEL_ID=<another model> python app.py` loads another checkpoint.
* With an NVIDIA GPU, install the CUDA build of PyTorch first (see https://pytorch.org). Without a GPU the app runs
  on the CPU, more slowly.

The app runs the model on your own computer. It uses no paid or online AI service.

## Repository contents
| Path | What it is |
|---|---|
| `app.py` | The Gradio web app (commented block by block) |
| `requirements.txt` | Libraries needed by the app |
| `notebook/lab04_grpo_pubmedqa.ipynb` | The training notebook as it ran on Kaggle, with all its outputs |
| `results/` | Plots and experiment log from the Kaggle run; re-test of the published model (`retest_results.json`, `test_predictions.csv`); app screenshot |
| `tools/retest_hf_model.py` | Script that re-tests the published model with the notebook's own split, prompt and evaluation code |
| `EXPLANATION.md` | Study guide: concepts, pipeline, notebook walk-through, results and likely questions |

## Reproduce
* **Training:** open `notebook/lab04_grpo_pubmedqa.ipynb` on Kaggle (T4 GPU, internet on), add `HF_TOKEN` as a
  Kaggle secret, then Run all.
* **Re-test the published model** (needs `datasets scikit-learn matplotlib pandas` in addition to the app's
  requirements):
  `python tools/retest_hf_model.py notebook/lab04_grpo_pubmedqa.ipynb results`

⚠️ Educational project. Not for clinical decisions.
