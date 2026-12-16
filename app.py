"""PubMedQA yes/no/maybe assistant — Qwen2.5-0.5B trained with GRPO (Lab 04, GenAI ING5).

What happens when the user clicks "Ask the model":
  question + context -> prompt (same format as in training) -> tokenizer -> our model generates text
  -> extract_answer() finds yes / no / maybe -> the answer and the reasoning are shown on the page.
Everything runs on this computer: no paid or online API is used.
"""
import os
import re

# Plain PyTorch only: do not download optimized "Hub kernels" (same setting as in training; they need Triton,
# which is not available on Windows).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import gradio as gr                     # builds the web interface
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# 1) Settings
# ---------------------------------------------------------------------------
# Which model to load: our trained model on the Hugging Face Hub (or a local folder).
# It can be changed without editing the code:  MODEL_ID=<other model> python app.py
MODEL_ID = os.environ.get("MODEL_ID", "mohenedbrk/tp4genai")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"        # use the GPU if there is one
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32   # 16-bit on GPU (less memory), 32-bit on CPU
MAX_CONTEXT_TOKENS = 380                                       # same context limit as in training

# Same instructions as in training: the model learned to answer in this exact format.
SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Read the context and the question. "
    "Think briefly (2-3 sentences) about what the evidence shows, then finish with exactly one line: "
    "'Answer: yes', 'Answer: no' or 'Answer: maybe'."
)

# ---------------------------------------------------------------------------
# 2) Load the tokenizer and the model (once, when the app starts)
# ---------------------------------------------------------------------------
# The first time, the files are downloaded from the Hub and kept in a cache on disk.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)                                          # text <-> token ids
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE).eval()  # eval() = inference mode


# ---------------------------------------------------------------------------
# 3) Read the final answer in the generated text (same parser as the training reward)
# ---------------------------------------------------------------------------
# Last "Answer: yes/no/maybe" in the text; otherwise the last yes/no/maybe word; otherwise None.
def extract_answer(text):
    t = text.lower()
    m = re.findall(r"answer\s*[:\-]?\s*\**\s*(yes|no|maybe)\b", t)
    if m:
        return m[-1]
    m = re.findall(r"\b(yes|no|maybe)\b", t)
    return m[-1] if m else None


# ---------------------------------------------------------------------------
# 4) Helper for the prompt: cut very long contexts to 380 tokens, exactly like in training
# ---------------------------------------------------------------------------
def truncate_context(text):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return text if len(ids) <= MAX_CONTEXT_TOKENS else tokenizer.decode(ids[:MAX_CONTEXT_TOKENS]) + " ..."


# ---------------------------------------------------------------------------
# 5) Answer one question (Gradio calls this function when the button is clicked)
# ---------------------------------------------------------------------------
@torch.no_grad()        # inference only: no gradients -> faster and less memory
def answer(question, context):
    if not question.strip():                              # empty question -> friendly message, no generation
        return "Please enter a question.", ""
    # 5a) build the prompt: system instructions + user message (same format as in training)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context: {truncate_context(context or 'No context given.')}\n\nQuestion: {question}"},
    ]
    # 5b) apply Qwen's chat template, then turn the text into token ids on the GPU/CPU
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    # 5c) generate up to 200 new tokens with greedy decoding (no randomness: same input -> same answer)
    out = model.generate(**enc, max_new_tokens=200, do_sample=False,
                         temperature=None, top_p=None, top_k=None,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
    # 5d) keep only the new tokens and turn them back into text (short reasoning + "Answer: ...")
    text = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    # 5e) extract yes / no / maybe and show it as a coloured badge
    label = extract_answer(text)
    badge = {"yes": "🟢 YES", "no": "🔴 NO", "maybe": "🟡 MAYBE"}.get(label, "⚪ (no clear answer)")
    return badge, text                                    # -> the two output boxes of the page


# Example shown under the form (clicking it fills the two input boxes)
EXAMPLE_CONTEXT = (
    "This randomized controlled trial enrolled 240 adults with mild hypertension. Patients receiving the "
    "low-sodium diet for 12 weeks showed a mean reduction of 8.2 mmHg in systolic blood pressure compared "
    "with 1.1 mmHg in the control group (p<0.001). No serious adverse events were reported."
)

# ---------------------------------------------------------------------------
# 6) The Gradio web interface
# ---------------------------------------------------------------------------
with gr.Blocks(title="PubMedQA GRPO assistant") as demo:
    # title and short description at the top of the page
    gr.Markdown(
        "# 🩺 PubMedQA assistant (GRPO-trained Qwen2.5-0.5B)\n"
        "Paste a biomedical **context** (e.g., an abstract) and a **question**. The model answers "
        "**yes / no / maybe** with a short justification.\n\n"
        f"Model: `{MODEL_ID}` · ⚠️ Educational project — not medical advice."
    )
    with gr.Row():                                     # two columns side by side
        with gr.Column():                              # left column = INPUTS
            q = gr.Textbox(label="Question", lines=2)
            c = gr.Textbox(label="Context", lines=10)
            btn = gr.Button("Ask the model", variant="primary")
        with gr.Column():                              # right column = OUTPUTS
            label_out = gr.Textbox(label="Final answer")               # the badge, e.g. "🟢 YES"
            text_out = gr.Textbox(label="Model reasoning", lines=10)   # the full generated text
    # On click: call answer(question, context) and put its 2 results into the 2 output boxes
    btn.click(answer, inputs=[q, c], outputs=[label_out, text_out])
    # a ready-made example the user can click
    gr.Examples(
        [["Does a low-sodium diet reduce systolic blood pressure in adults with mild hypertension?", EXAMPLE_CONTEXT]],
        inputs=[q, c],
    )

# Start the local web server, then open http://127.0.0.1:7860 in a browser.
# GRADIO_SHARE=1 also creates a temporary public *.gradio.live link.
if __name__ == "__main__":
    demo.launch(share=os.environ.get("GRADIO_SHARE", "0") == "1")
