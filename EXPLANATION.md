# Lab 04 — Study guide for the oral presentation

**Project:** teach a small language model to answer medical research questions with **yes / no / maybe**, using
**reinforcement learning (GRPO)**, then publish it and use it in a **web app**.

> How to read this guide: sections a–c give the big picture, d–e follow the code, f gives our real numbers,
> g–h prepare you for the questions. Every technical word is explained the first time it appears.

---

## a) The project in 5 lines

1. We took a small open language model (**Qwen2.5-0.5B-Instruct**) and taught it to read a medical research abstract
   and answer a question with **yes / no / maybe** (PubMedQA dataset: 700 training, 100 validation, 200 test questions).
2. We trained it with **reinforcement learning (GRPO)**: for each question the model writes **8** answers, each gets
   **1** if correct and **0** if not, and the model learns to prefer the answers that beat the group average. Only
   small **LoRA** adapters (≈ 1.8 % of the weights) were trained, for 200 steps on a free **Kaggle T4 GPU**.
3. We chose the settings on the validation set, changing one at a time: a higher learning rate (5e-5) and 8 answers
   per question helped (validation accuracy 0.69 → 0.71 → 0.73); removing the KL "leash" (beta = 0) or more
   randomness (temperature 1.1) made it worse (0.58 and 0.55).
4. On the 200 test questions (used once): **accuracy 54.5 % → 63.0 %**, **macro-F1 0.302 → 0.439**. The base model
   answered "yes" to almost everything; the trained one now finds **47 of the 67 "no" questions (before: 8)**.
5. The model is public at **https://huggingface.co/mohenedbrk/tp4genai** and is used by a **Gradio web app**
   (https://github.com/MohanedGobbi/tpgenai4) that runs on our own computer, with no paid API.

---

## b) Key concepts, in simple words

### LLM (Large Language Model)
A program that has read a huge amount of text and learned one skill: **predict the next piece of text**.
Text is cut into **tokens** (pieces of words; "hypertension" may be 3 tokens). The model looks at all the
tokens so far and gives a probability to every possible next token, picks one, adds it, and repeats.

*Example:* after "The capital of France is", the token " Paris" gets a very high probability.

Our LLM is **Qwen2.5-0.5B-Instruct**: 0.5 billion **parameters** (the numbers inside the network that were learned),
already trained by its authors to follow instructions in a chat format.

### Fine-tuning
Taking a model that already knows a lot and **training it a little more** on our own task, so it gets better at
that task. It is much cheaper than training from zero.

*Example:* Qwen already understands English and some biology. Fine-tuning teaches it to read an abstract and
finish with "Answer: yes/no/maybe" correctly more often.

### Reinforcement learning (RL): agent, action, reward
RL is learning by **trial and error with a score**.

| RL word | General meaning | In our project |
|---|---|---|
| **Agent** | the one who acts and learns | the LLM (also called the **policy**) |
| **State / input** | what the agent sees | the prompt: instructions + context + question |
| **Action** | what the agent does | the text it writes (short reasoning + "Answer: ...") |
| **Reward** | a score for the action | **1** if the final answer is correct, **0** otherwise |

*Example:* a child learning to throw a ball into a basket. Nobody shows the perfect movement; the child tries,
sees "in" (reward 1) or "out" (reward 0), and slowly does more of what worked.

Difference with normal (supervised) training: in supervised fine-tuning we must give the model the **exact text**
to copy. In RL we only say **how good** its own text was.

### GRPO (Group Relative Policy Optimization)
The RL algorithm we use (from the DeepSeek team, implemented in the TRL library). For **each question**:

1. **Sample a group** of answers: the model writes *G* different answers (G = `num_generations`: 4 in our first
   run, **8 in the final model**).
   They differ because we sample with randomness (temperature).
2. **Score** each answer with the reward (0 or 1).
3. **Compare each answer to the group average**: advantage = (reward − group mean) / group standard deviation.
   Above average → positive advantage; below average → negative.
4. **Update the model**: make the words of the answers with a positive advantage *more* likely, and those with a
   negative advantage *less* likely. A small **KL penalty** stops the model from changing too much.

*Example (gold answer = "no"):*

| Sampled answer | Reward | Advantage (reward − mean 0.5, ÷ std ≈ 0.58) | Effect |
|---|---|---|---|
| "... Answer: no" | 1 | +0.87 | pushed **up** |
| "... Answer: yes" | 0 | −0.87 | pushed **down** |
| "... Answer: no" | 1 | +0.87 | pushed **up** |
| "... Answer: maybe" | 0 | −0.87 | pushed **down** |

Important consequence: if **all 4 answers get the same reward** (all right or all wrong), every advantage is 0, so
that question teaches nothing at this step. The model learns from questions where it **sometimes** succeeds.

Why "group relative"? Older methods (PPO) need a second neural network (a "critic") to guess how good an answer
should be. GRPO simply uses **the average of the group** as that guess, so it needs less memory — important on a
free Kaggle T4 GPU.

### KL penalty and beta
**KL divergence** measures how different two probability distributions are (0 = identical). GRPO adds
`beta × KL(new model ‖ original model)` to the loss, so the model is punished if it drifts too far from the original
Qwen.

* **beta = 0.04** (our baseline): a soft leash. The model can improve the answer but keeps its general language skills.
* **beta = 0**: no leash. Learning can be faster, but the model may "forget" or produce strange text.

*Analogy:* a student allowed to change their exam method, but with a small fine for every big change, so they do not
throw away everything they knew.

### LoRA (Low-Rank Adaptation) — why we train only small adapters
Instead of changing all 494 million parameters, we **freeze** them and add small extra matrices (**adapters**) next to
the attention and MLP layers. For a weight matrix *W* (size d × k) LoRA learns two thin matrices *B* (d × r) and
*A* (r × k), and the layer uses *W + B·A*. With rank **r = 16** this is about **8.8 million trainable parameters,
≈ 1.8 % of the model**.

Why:
* **Memory**: gradients and optimizer states are needed only for 1.8 % of the numbers → it fits easily on a free
  Kaggle T4 GPU (16 GB), even with 8 sampled answers per question.
* **Speed** and **less overfitting** (fewer numbers to fit on 700 questions).
* **Free reference model for the KL penalty**: turning the adapters off gives back the original model, so we do
  not need a second copy in memory.
* At the end we **merge** B·A into W, which gives one normal model file for the app.

### Quantization / fp16 / bf16 (number precision)
Every parameter is a number stored with some precision:

| Format | Bytes per number | Our 0.5 B model | Notes |
|---|---|---|---|
| fp32 (32-bit float) | 4 | ≈ 2.0 GB | full precision |
| **bf16** (16-bit "brain float") | 2 | ≈ 1.0 GB | same range as fp32, less precise; supported by RTX 30xx |
| **fp16** (16-bit float) | 2 | ≈ 1.0 GB | more precise than bf16 but small range (can overflow); T4 GPUs only have this |
| int8 / int4 (quantization) | 1 / 0.5 | ≈ 0.5 / 0.25 GB | stores numbers as small integers; we did **not** need it |

We trained on Kaggle's **T4 GPU with fp16 mixed precision** (the weights stay in fp32, the heavy maths runs in
16 bits; the T4 has no bf16) and saved the merged model in **fp16** for the app. *Quantization* means going further (8 or 4 bits) to save memory; a
0.5 B model is small enough that we did not need it.

### Train / validation / test split, and why the test set is used only once
We split the 1,000 questions into three groups that never overlap (*stratified*: each keeps the same share of
yes/no/maybe, with a fixed seed so it is reproducible):

* **Train (700)**: the model learns from these.
* **Validation (100)**: we use them to **choose** (which hyper-parameters are best).
* **Test (200)**: locked away and used **once**, at the very end.

*Why only once?* If we looked at the test score and then changed something, we would slowly tune the model to those
200 questions, and the score would no longer be an honest estimate of how it does on **new** questions.
*Analogy:* you can do practice exams (validation) as often as you like, but the final exam (test) only once.

### Accuracy vs macro-F1
* **Accuracy** = correct answers / all answers. It equals the **mean reward**.
* **Precision** for a class = of the times the model said "maybe", how many were really "maybe".
  **Recall** = of the real "maybe" questions, how many did the model find. **F1** = the harmonic mean of the two.
* **Macro-F1** = the average of F1(yes), F1(no) and F1(maybe): **each class counts the same**.

*Why both?* Our data is unbalanced (≈ 55 % yes, 34 % no, 11 % maybe). A lazy model that **always says "yes"** gets
≈ 55 % accuracy, but its macro-F1 is only ≈ 0.24 (F1 = 0.71 for yes, 0 for no, 0 for maybe → 0.71 / 3).
Macro-F1 shows whether the model really handles **all three** answers.

---

## c) The full pipeline

```mermaid
flowchart LR
    A[PubMedQA pqa_labeled<br/>1,000 questions] --> B[Stratified split<br/>700 / 100 / 200]
    B --> C[Prompt<br/>system instructions + context + question]
    C --> D[Qwen2.5-0.5B + LoRA<br/>samples G answers per question<br/>G = 8 in the final run]
    D --> E[Reward<br/>1 if correct, 0 otherwise]
    E --> F[GRPO update<br/>advantage = reward vs group average<br/>+ KL penalty]
    F -->|repeat for every step| D
    F --> G[Evaluation<br/>validation: choose settings<br/>test: once]
    G --> H[Merge LoRA + push<br/>to Hugging Face Hub]
    H --> I[Gradio web app<br/>app.py]
```

The same in plain text:

```
 PubMedQA (1,000 Q)                                                   +--------------------------+
        |                                                             |   repeated for every     |
        v                                                             |   training step          |
 split 700 / 100 / 200 --> PROMPT --> MODEL writes G answers --> REWARD 0/1 --> GRPO UPDATE (LoRA)
                                                                                     |
                                                                                     v
                                     EVALUATION (val: choose settings, test: once at the end)
                                                                                     |
                                                                                     v
                                        MERGE + PUSH to the Hugging Face Hub (public model)
                                                                                     |
                                                                                     v
                                     WEB APP (Gradio, app.py) downloads the model and answers users
```

---

## d) Walk-through of the notebook, section by section

| # | Section | Main code | What it does and why |
|---|---|---|---|
| 0 | Setup | `pip install`, imports, `HF_TOKEN` | Installs and imports the libraries; reads the Hugging Face token from the Kaggle secrets (needed only for the upload at the end); prints the GPU name and library versions. |
| 1 | Configuration | `QUICK_MODE`, `BASE_HP`, `SEARCH_PLAN` | All settings in one place: model name, Hugging Face repo (`mohenedbrk/tp4genai`), GitHub repo, text lengths (context cut to 380 tokens, answers up to 160 tokens in training), number of steps (60 per experiment, 200 for the final run), the baseline hyper-parameters and the list of one-change experiments. |
| 2 | Data | `load_dataset`, `train_test_split` | Downloads PubMedQA, keeps question / context / answer, makes the stratified 700/100/200 split with seed 42. |
| 3 | Prompt format | `build_messages`, `truncate_context`, `to_rl_dataset` | Builds the chat prompt: a system message ("think briefly, finish with *Answer: yes/no/maybe*") and a user message with context + question. Makes the training dataset with a `prompt` and an `answer` column. |
| 4 | Reward | `extract_answer`, `correctness_reward` | Given by the lab, unchanged. Reads the last "Answer: …" (or the last yes/no/maybe word) and returns 1.0 if it equals the gold label, else 0.0. Four `assert` tests check it. |
| 5 | Evaluation helpers | `generate`, `evaluate` | Lets a model answer a list of prompts with greedy decoding (no randomness) and computes accuracy, macro-F1 and the format rate. |
| 6 | Baseline | `evaluate(base_model, ...)` | Scores the original Qwen **before** RL on validation and test → the "before" numbers. |
| 7 | GRPO training function | `make_grpo_config`, `train_grpo` | Writes the training settings and runs `GRPOTrainer` with LoRA and our reward. Each run starts from a fresh copy of Qwen with the same seed. |
| 8 | Hyper-parameter experiments | loop over `plan` | Run 1 = baseline; each next run changes **one** hyper-parameter of the best setup so far; a change is kept only if validation accuracy improves. Every run goes to the experiment log (CSV + plot). |
| 9 | Final training | `train_grpo(best_hp, "final", 200)` | Longer training with the best settings; plots reward, KL and answer length; scores on the full validation set. |
| 10 | Test evaluation | `evaluate(final, test)` | The one and only test evaluation; before/after table; confusion matrices; `results.json`. |
| 11 | Five examples | `rng.sample` | 3 correct + 2 failures from the test set, printed in full. |
| 12 | Save and push | `save_pretrained`, `merge_and_unload`, `upload_folder` | Saves the adapter, merges it into the model (fp16), writes a model card and uploads everything to the Hugging Face Hub → https://huggingface.co/mohenedbrk/tp4genai |
| B | Web app | `%%writefile app.py`, `README.md` | Writes the Gradio app, `requirements.txt` and the README with the real results into `pubmedqa-grpo-app/`, tests the app on one question and gives a public link, copies the plots to `results/` and pushes the folder to GitHub. |

### Every GRPO hyper-parameter, explained

| Hyper-parameter | Our value | Meaning | Example / intuition |
|---|---|---|---|
| `learning_rate` | 2e-5 (baseline) → **5e-5 kept** | How big each update of the LoRA weights is. | Too big: the model jumps around and can break; too small: it barely changes in 60 steps. |
| `num_generations` (G) | 4 (baseline) → **8 kept** | Answers sampled per question; the group used for the average. | More answers = a better group average and more chances that the group contains both right and wrong answers (so it can learn), but more memory and time. |
| `beta` | **0.04 kept** (0 tried) | Weight of the KL penalty. | Higher = stays closer to the original Qwen. |
| `temperature` | **0.9 kept** (1.1 tried) | Randomness when sampling training answers. | 0 = always the same answer (no exploration); higher = more varied answers, so the group contains both right and wrong ones. |
| `lora_r` | 16 | Rank (size) of the LoRA adapters. | r = 16 → ≈ 8.8 M trainable parameters. |
| `per_device_train_batch_size` × `gradient_accumulation_steps` | 8 × 2 = 16 | Sampled answers used for one update. With G = 8: 16 = 2 questions × 8 answers (with G = 4: 4 questions × 4 answers). | The GPU processes 8 answers at a time and adds up 2 small batches before each update. |
| `max_completion_length` | 160 tokens | Longest answer the model may write during training. | Enough for 2–3 sentences + "Answer: …"; longer answers are cut (and then usually get reward 0). |
| `max_steps` | 60 per experiment, 200 final | Number of updates. | Final run: 200 steps × 16 answers = 3,200 sampled answers; with G = 8 that is 400 different questions ≈ 57 % of the 700 training questions. |
| `lr_scheduler_type`, `warmup_ratio` | cosine, 5 % | The learning rate rises during the first 5 % of steps, then slowly decreases to 0. | Avoids big jumps at the start and settles the model at the end. Note: TRL 1.20 (used on Kaggle) no longer has `warmup_ratio`, and the notebook keeps only arguments that exist, so our run had no warmup, only the cosine decay. |

---

## e) How the web app works

```mermaid
flowchart LR
    U[User in the browser] -->|types question + context,<br/>clicks Ask the model| G[Gradio interface]
    G -->|calls answer question, context| P[app.py]
    P --> T[Tokenizer<br/>chat template, text to token ids]
    T --> M[Our GRPO model<br/>generate, greedy, up to 200 tokens]
    M --> D[Tokenizer decode<br/>token ids to text]
    D --> X[extract_answer<br/>yes / no / maybe]
    X -->|badge + reasoning| G
    G --> U
```

**When the app starts** (`python app.py`):
1. It reads `MODEL_ID` (our Hugging Face model name; it can be changed with an environment variable).
2. It downloads the model **once** from the Hub (then it is cached on disk) and loads it on the GPU (fp16) or the
   CPU (fp32).
3. Gradio builds the page: two input boxes (Question, Context), a button, two output boxes (Final answer,
   Model reasoning), and one clickable example. It serves it at http://127.0.0.1:7860.

**When the user clicks "Ask the model":**
1. Gradio calls `answer(question, context)`.
2. The function builds **exactly the same prompt as in training** (same system message, context cut to 380 tokens).
3. The tokenizer applies Qwen's chat template and converts the text to token ids.
4. `model.generate(...)` writes up to 200 new tokens with **greedy decoding** (same question → same answer).
5. The new tokens are decoded back to text, e.g. *"The trial shows a significant reduction … Answer: yes"*.
6. `extract_answer` (the same parser as the reward) finds "yes", and the app shows **🟢 YES** plus the reasoning.

**Why it runs locally with no paid API:** the model is small (≈ 1 GB in fp16) and is downloaded once and run by
PyTorch on our own computer. No text is sent to any online AI service, so it is free, private, and works offline
once the model is cached.

---

## f) Our results, explained

### The main numbers (test set: 200 questions the model never trained on, used once)

| Metric | Base model (before RL) | GRPO model (after RL) | Change |
|---|---|---|---|
| Accuracy (= mean reward) | 0.545 (109 / 200) | **0.630 (126 / 200)** | +8.5 points, +17 questions |
| Macro-F1 | 0.302 | **0.439** | +0.137 |
| Answer-format rate | 0.94 | **1.00** | the trained model always gives a clear answer |

*Where do the numbers come from?* From the Kaggle run (they are also on the Hugging Face model card). We then
**re-tested the published model on our own PC** (RTX 3050, 4 GB) with the notebook's own split, prompt and
evaluation code, and got **exactly the same accuracy and macro-F1**. So the model on Hugging Face is really the one
we evaluated.

### What really changed: class by class

| Gold answer | Questions | Base: correct | GRPO: correct | Base recall → GRPO recall |
|---|---|---|---|---|
| yes | 111 | 101 | 79 | 91 % → 71 % |
| no | 67 | 8 | **47** | 12 % → **70 %** |
| maybe | 22 | 0 | 0 | 0 % → 0 % |

*Recall* = of the real "no" questions, how many the model found.

How often each model gives each answer:

| | says "yes" | says "no" | says "maybe" | no clear answer |
|---|---|---|---|---|
| Base model | 179 | 9 | 0 | 12 |
| GRPO model | 114 | 86 | 0 | 0 |

**How to explain it:** the base model is almost a "yes machine". Since 55 % of the answers are "yes", that already
gives 54.5 % accuracy, but it is useless for "no" questions. The reward punished every wrong "yes", so GRPO taught the
model to **actually read the evidence and say "no" when the study finds no effect**. It now gets 39 more "no"
questions right, and loses 22 "yes" questions (it sometimes says "no" too quickly): **net +17 correct answers**.
This is why macro-F1 (which counts each class equally) improves much more (+45 %) than accuracy (+16 %).

**"maybe" is never predicted** by either model (0 of 22). It is rare (only ≈ 77 training questions) and subtle, so
during training a group of 8 answers almost never contained a correct "maybe" to learn from. Because F1(maybe) = 0,
the best macro-F1 this model could reach without "maybe" is about 0.67.

### Other things we observed
* **Format:** the base model gave no yes/no/maybe in 12 of 200 answers (counted as wrong); the GRPO model always does.
* **Answer first:** all 200 GRPO answers **start** with "Answer: …" and then explain (≈ 47 words on average vs ≈ 25
  for the base model). The instructions asked to *finish* with the answer, but the reward only checks the final
  answer word, so the model found its own format. It is not cheating: the reward still needs the correct label.
* **Validation vs test:** on the validation set the accuracy went 0.580 → **0.730**, higher than on the test set
  (0.630). That is expected: we *chose* the settings with the validation set, so it is a bit optimistic. The test
  number is the honest one.

### Is the improvement real?
We compared the two models **on the same 200 questions** (McNemar's test): the GRPO model is right where the base
model was wrong on **45** questions, and the opposite happens on **28** questions. The p-value is **0.06**, so for
accuracy alone the gain is *likely* real but not proven at the usual 5 % level with only 200 questions. The change on
"no" questions (8 → 47 correct) is far too large to be luck.

### Hyper-parameter experiments (validation set, 60 steps each, on the Kaggle T4)
The base model scores 0.58 accuracy and 0.313 macro-F1 on the validation set.

| Run | Change (one at a time) | Val accuracy | Val macro-F1 | Minutes | Kept? |
|---|---|---|---|---|---|
| 1 | baseline: lr 2e-5, G = 4, beta 0.04, temperature 0.9, r = 16 | 0.69 | 0.470 | 14.1 | ✅ |
| 2 | learning rate 2e-5 → 5e-5 | 0.71 | 0.484 | 12.8 | ✅ |
| 3 | num_generations 4 → 8 | **0.73** | **0.496** | 14.1 | ✅ |
| 4 | beta 0.04 → 0 | 0.58 | 0.310 | 5.0 | ❌ |
| 5 | temperature 0.9 → 1.1 | 0.55 | 0.237 | 14.1 | ❌ |
| final | best setting, 200 steps | 0.73 | 0.508 | 45.4 | (used for the test) |

**How to read it:**
* **Run 1** already jumps from 0.58 to 0.69: the first 60 steps of RL give the biggest gain.
* **Run 2:** a bigger learning rate lets the model change more in only 60 steps (+2 points).
* **Run 3:** with 8 answers per question, more groups contain both right and wrong answers, so more questions give
  a learning signal (+2 points).
* **Run 4 (no KL penalty) failed:** without the "leash", the model's answers became very short (the validation took
  6 seconds instead of about a minute, and the training only 5 minutes) and the score fell back to the base level.
  This is a nice illustration of why the KL penalty exists.
* **Run 5 (more randomness) failed:** with temperature 1.1 the sampled answers are noisier, and the model drifted
  towards "yes": its macro-F1 (0.237) is close to that of always answering "yes" (≈ 0.24).
* **Final run:** 200 steps gave the **same accuracy as run 3 after 60 steps** (0.73) and a slightly better macro-F1.
  So longer training did not help much: a limitation to mention.
* Each step uses 16 sampled answers, i.e. only 2–4 questions, so the training reward per step is very noisy and is
  not a fair way to compare runs; that is why we compare runs on the validation set.

### Training curves of the final run (`results/final_reward_curve.png`)
* **Reward:** jumps around between 0 and 1 from step to step (each step sees only 2 new questions); its rolling mean
  stays around 0.5–0.8. It does not climb smoothly because every step uses *different* questions, some easy, some hard.
* **KL to the original model:** stays small (mostly under 0.1, a few spikes up to ≈ 0.23): the model changed its
  answers without drifting far from Qwen, as intended with beta = 0.04.
* **Answer length:** about 40 tokens at step 1, above 100 tokens during the first 30 steps, then 40–60, and 60–90 at
  the end. The model is free to choose its length; the reward only checks the final answer.

### Small quirks in the Kaggle output (in case a professor notices them)
* **"Prompt length (tokens): mean 2, max 2"** is a display bug, not a real length: in the new transformers version,
  `apply_chat_template(..., tokenize=True)` returns a small dictionary (2 keys) instead of a list of tokens, so `len()`
  gives 2. With the same tokenizer the real prompt length is **386 tokens on average, 494 at most** (we measured it
  with `return_dict=False`). Training was not affected.
* **No warmup:** the notebook asks for `warmup_ratio=0.05`, but TRL 1.20 (the version printed by the setup cell) no
  longer has this argument, and the notebook keeps only arguments that exist, so the run used the cosine decay
  without warmup. Same for `max_prompt_length`, which had no effect anyway (prompts are under 512 tokens).
* **The GitHub push from Kaggle failed** (error 403: the token saved in Kaggle was not allowed to write to the
  repository), so we pushed the code from our PC instead.

### Five examples (from the test set)
1. *Does frozen section alter surgical management of multinodular thyroid disease?* Gold **no**, model **no** ✅
2. *Does viral co-infection influence the severity of acute respiratory infection in children?* Gold **no**:
   base said **yes**, GRPO says **no** ✅ (a typical fix made by RL)
3. *Is the holmium:YAG laser the best intracorporeal lithotripter for the ureter?* Gold **yes**, model **yes** ✅
4. *Are head and neck specific quality of life measures necessary?* Gold **yes**: base said **yes**, GRPO says
   **no** ❌ (over-correction towards "no")
5. *Residual fundus or neofundus after laparoscopic sleeve gastrectomy: is fundectomy safe and effective as revision
   surgery?* Gold **maybe**, model **yes** ❌ (the model never says "maybe")

---

## g) Limitations and possible improvements

**Limitations**
* **Small model** (0.5 B parameters): limited medical knowledge and reasoning.
* **Small and unbalanced data**: 700 training questions, only ≈ 11 % "maybe".
* **Short training**: with G = 8, 200 steps show the model only 400 of the 700 training questions; experiments used
  only 60 steps, so the best setting for 60 steps may not be the best for 200. In fact the final 200-step run reached
  the same validation accuracy (0.73) as the 60-step run 3.
* **Noisy model selection**: the validation set has only 100 questions, so one question = 1 point of accuracy. Runs 2
  and 3 were kept for a gain of only 2 questions each, which could partly be luck.
* **One seed**: we did not repeat runs with different seeds, so we cannot give error bars.
* **The reward checks only the final word**, not the reasoning: an answer can be right for the wrong reason.
* **Context cut to 380 tokens**: part of a long abstract may be lost.
* **Not for clinical use**: answers can be wrong and must never guide medical decisions.

**Possible improvements**
* Train longer, try a bigger model (Qwen2.5-1.5B or 3B) on a bigger GPU.
* Use faster generation (vLLM) to afford more steps (several passes over the data) and bigger groups (G = 16).
* Balance the training data (show "maybe" questions more often).
* Start with a short supervised fine-tuning (SFT) on the expert answers, then GRPO.
* Repeat runs with several seeds and report the mean ± standard deviation.
* *Outside this lab's rules:* add a small reward for a well-formatted answer, or a reward for good reasoning.

---

## h) Likely professor questions, with short answers

**1. Why GRPO and not supervised fine-tuning (SFT)?**
SFT needs a full target text to copy (a written explanation for every question); PubMedQA gives us mainly the
final label. With GRPO the model writes its **own** reasoning and is only told whether the final answer is right, so
it learns what *leads* to correct answers instead of copying someone's style. It is also exactly what this lab asks:
learning from a reward.

**2. Why is the reward only 0 or 1?**
It is the lab's rule, and it is the simplest honest signal: the only thing we can check automatically is whether
yes/no/maybe matches the expert label. A softer reward (for format, length, …) could be "gamed" by the model.
GRPO works well with 0/1 rewards because it compares answers **inside a group**: a 1 among 0s stands out.

**3. What does beta do?**
It is the weight of the KL penalty: it keeps the trained model close to the original Qwen. Higher beta = safer but
slower learning; beta = 0 = no limit (faster, but risk of forgetting or strange text). We tested 0.04 vs 0: removing
the penalty made the answers very short and dropped the validation accuracy from 0.73 to 0.58 (the base model's
level), so we kept beta = 0.04.

**4. Why LoRA?**
We train ≈ 8.8 M parameters (1.8 %) instead of 494 M: it fits on a free GPU, it is faster, it overfits less on 700
questions, and disabling the adapters gives the original model for free as the KL reference. At the end we merge
the adapters into the model, so the app loads one normal model.

**5. Why did you choose Qwen2.5-0.5B-Instruct?**
It is small enough to train with RL on a free Kaggle T4 and to run the app on our 4 GB laptop GPU (or even a CPU), it is open (no paid API), it already
follows chat instructions (so it can produce "Answer: yes/no/maybe" from the start), and its baseline is far from
perfect, so RL has something to improve.

**6. How do you avoid overfitting?**
(a) LoRA: few trainable parameters; (b) LoRA dropout 0.05; (c) the KL penalty keeps the model near the original;
(d) short training (≈ 1 pass over the data); (e) we **choose** settings on the validation set and report the
**test** set, which the model never trained on. If the model memorised the training set, the validation/test
scores would not go up.

**7. Why evaluate on the test set only once?**
Every time we look at a score and change something, we adapt to that data. If we did that with the test set, the
final number would be too optimistic. Choosing with validation and testing once gives an honest estimate on unseen
questions.

**8. How does the app use your model?**
`app.py` downloads our merged model from the Hugging Face Hub by its name, builds the same prompt as in training,
generates an answer with greedy decoding on our own computer, extracts yes/no/maybe with the same parser as the
reward, and shows it in the Gradio page with the reasoning. No external AI service is called.

**9. What is the difference between GRPO and PPO?**
Both push the model toward answers with a positive *advantage*. PPO estimates "how good should this answer be" with
a second network (a critic/value model) that must also be trained. GRPO replaces the critic with the **average reward
of the group** of answers to the same question: simpler and much less memory.

**10. What happens when all the answers of a group get the same reward?**
All advantages are 0, so that question gives no learning signal at this step. That is why sampling with some
randomness (temperature 0.9) matters: we want groups that contain both right and wrong answers.

**11. Why sample with temperature during training but use greedy decoding for evaluation and the app?**
Training needs **variety** (to compare different answers). Evaluation and the app need **stable, reproducible**
answers: greedy decoding always picks the most likely token, so the same question always gives the same answer.

**12. Why report macro-F1 and not only accuracy?**
The classes are unbalanced (≈ 55 % yes). Always answering "yes" gives ≈ 55 % accuracy but a macro-F1 of only
≈ 0.24. Macro-F1 gives the same weight to yes, no and maybe, so it shows whether the model handles all three.

**13. Why does the model have trouble with "maybe"?**
"maybe" is rare (≈ 11 % of the data, so only ≈ 77 training questions) and hard to define: experts say "maybe" when
the evidence is mixed or limited, which is subtle even for humans. During RL a group rarely contains a correct
"maybe", so the model gets few positive signals for it. In our results the model **never** answers "maybe"
(0 of 22 test questions); fixing this would need, for example, showing "maybe" questions more often.

**14. Where did you train the model, and what did you run on your own computer?**
The real training ran on a free **Kaggle T4 GPU (16 GB)**, with the settings of the notebook: fp16, 8 answers per
micro-batch × 2 accumulation steps, evaluation batch 16, and all four experiments (including G = 8). Each
experiment took about 13–14 minutes and the final 200-step run 45 minutes (≈ 14 seconds per step). Our laptop GPU
(RTX 3050, 4 GB) was too small and slow for the full RL run (in a short test, one training step took about a minute
and the memory overflowed into normal RAM), so we used it to test that every cell works, to **re-test the published
model** on the same test set, and to **run the web app**. The data, prompt, reward and algorithm are the same everywhere.

**15. Is the improvement real or luck?**
The settings were chosen on validation and the test set was used once, so there is no test-set tuning. With 200
test questions one standard error is ≈ 3.4 accuracy points (√(0.63 × 0.37 / 200)), and our gain is 8.5 points.
Comparing both models on the same questions (McNemar's test: 45 questions fixed, 28 broken) gives p = 0.06: likely
real, but not proven at the 5 % level for accuracy alone. The change on "no" questions (8 → 47 correct out of 67)
is far too large to be luck. We also used a single seed, so we cannot give error bars.

**16. Can the model "cheat" the reward?**
The parser takes the **last** "Answer: …", so writing several answers does not help; a missing answer gets 0. But
the reward does not check the reasoning, so the model could give a correct label with weak reasoning — a known
limitation of outcome-only rewards.
