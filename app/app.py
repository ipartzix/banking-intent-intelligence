# app/app.py
"""Banking intent classifier - Gradio UI (Qwen3-0.6B + LoRA v2, with out_of_scope)."""
import html
import json
import re
import time
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from messages import MESSAGES

# ----------------------------------------------------------------- config
HERE = Path(__file__).parent
REPO = "ipartzix/qwen3-0.6b-banking-intent"
GITHUB = "https://github.com/ipartzix/banking-intent-intelligence"
OOS_LABEL = "out_of_scope"
MAX_CHARS = 500
MAX_MSG_TOKENS = 200
LOW_CONF = 0.50  # retune on your 400 test messages

PROMPT = (
    "Classify the banking customer message into one intent.\nMessage: {text}\nIntent:"
)  # must match src training prompt exactly

OOS_MESSAGE = (
    "This isn't something I can help with here. "
    "I handle card, transfer and account questions."
)
UNSURE_MESSAGE = "I'm not sure what you mean. Could you rephrase your question?"

LABELS = json.loads((HERE / "labels.json").read_text())
assert OOS_LABEL in LABELS, "labels.json must include 'out_of_scope' for the v2 model"

# ------------------------------------------------------------------ model
tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO).float().eval()
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


@torch.no_grad()
def predict(text: str) -> tuple[str, float]:
    """Greedy decode. Returns (label, sequence probability)."""
    enc = tok(PROMPT.format(text=text), return_tensors="pt", add_special_tokens=False)
    out = model.generate(
        **enc,
        max_new_tokens=24,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=PAD,
        eos_token_id=tok.eos_token_id,
    )
    trans = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
    new = out.sequences[0, enc["input_ids"].shape[1]:]
    label = tok.decode(new, skip_special_tokens=True).strip()
    prob = float(torch.exp(trans[0].sum()))
    return label, prob


def build_response(label: str, prob: float) -> dict:
    if prob < LOW_CONF:
        return {"status": "unsure", "message": UNSURE_MESSAGE}
    if label == OOS_LABEL:
        return {"status": "out_of_scope", "message": OOS_MESSAGE}
    return {
        "status": "answered",
        "message": MESSAGES.get(label.lower(), f"Detected intent: {label}"),
    }


# ---------------------------------------------------------------- html bits
STATUS_LABEL = {"answered": "Matched", "out_of_scope": "Out of scope", "unsure": "Low confidence"}


def panel(inner: str, kind: str = "idle") -> str:
    return f'<div class="panel {kind}">{inner}</div>'


def idle_html(msg="Type a customer message and press Classify.") -> str:
    return panel(
        '<div class="eyebrow">Result</div>'
        f'<div class="hint">{msg}</div>'
        '<div class="hint small">The detected intent, a confidence score and a suggested '
        "reply will appear here.</div>"
    )


def result_html(kind, label, prob, msg, dt, seen_text, n_tok, truncated) -> str:
    nice = html.escape(label.replace("_", " ").rstrip("?")).capitalize() if label else "Not sure"
    code = html.escape(label) if label else "no valid label"
    note = ", truncated" if truncated else ""
    return panel(
        f'<div class="topline"><span class="eyebrow">Detected intent</span>'
        f'<span class="pill {kind}"><i></i>{STATUS_LABEL[kind]}</span></div>'
        f'<div class="intent">{nice}</div>'
        f'<div class="code">{code}</div>'
        f'<div class="metrics">'
        f'<div class="m"><b>{prob:.0%}</b><span>Confidence</span>'
        f'<div class="bar"><i style="width:{min(prob, 1) * 100:.0f}%"></i></div></div>'
        f'<div class="m"><b>{dt:.1f}s</b><span>Response time</span></div>'
        f'<div class="m"><b>{n_tok}</b><span>Input tokens{note}</span></div>'
        f"</div>"
        f'<div class="eyebrow gap-top">Suggested reply</div>'
        f'<div class="reply">{html.escape(msg)}</div>'
        f'<div class="seenbox"><span class="eyebrow">Model saw</span> {html.escape(seen_text)}</div>',
        kind,
    )


HEADER = f"""
<div class="mast">
  <div>
    <div class="brand">Banking Intent Classifier</div>
    <div class="sub">A 0.6B model fine-tuned with LoRA sorts customer messages into 77 banking intents.</div>
  </div>
  <div class="links">
    <a href="{GITHUB}" target="_blank">Code</a>
    <a href="https://huggingface.co/{REPO}" target="_blank">Model</a>
    <span>Banking77 &middot; CC BY 4.0</span>
  </div>
</div>
"""


# ---------------------------------------------------------------- classify
def classify(raw: str):
    text = re.sub(r"\s+", " ", (raw or "")).strip()[:MAX_CHARS]
    if not text:
        yield idle_html("Please enter a message first.")
        return

    ids = tok(text, add_special_tokens=False)["input_ids"]
    truncated = len(ids) > MAX_MSG_TOKENS
    if truncated:
        text = tok.decode(ids[:MAX_MSG_TOKENS]).strip()
    n_tok = min(len(ids), MAX_MSG_TOKENS)

    yield idle_html("Classifying&hellip;")
    try:
        t0 = time.time()
        label, p = predict(text)
        dt = time.time() - t0
        if label in LABELS:
            r = build_response(label, p)
        else:  # model produced an invalid label
            label, p = "", 0.0
            r = {"status": "unsure", "message": UNSURE_MESSAGE}
    except Exception as e:  # noqa: BLE001
        yield idle_html(f"Something went wrong ({html.escape(type(e).__name__)}). Try again.")
        return

    yield result_html(r["status"], label, p, r["message"], dt, text, n_tok, truncated)


# ---------------------------------------------------------------- theme + css
FORCE_LIGHT = """
() => {
  document.body.classList.remove('dark');
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url);
  }
}
"""

SCROLL = """() => {
  if (window.innerWidth <= 800) {
    const el = document.getElementById('result');
    if (el) el.scrollIntoView({behavior: 'smooth', block: 'start'});
  }
}"""

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.stone,
    neutral_hue=gr.themes.colors.stone,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(
    body_background_fill="#f4f1ea", body_background_fill_dark="#f4f1ea",
    body_text_color="#17191c", body_text_color_dark="#17191c",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_border_width_dark="0px",
    block_shadow="none", block_shadow_dark="none",
    input_background_fill="#ffffff", input_background_fill_dark="#ffffff",
    input_border_color="#bfb8a6", input_border_color_dark="#bfb8a6",
    button_primary_background_fill="#17191c", button_primary_background_fill_dark="#17191c",
    button_primary_background_fill_hover="#000000", button_primary_background_fill_hover_dark="#000000",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&family=JetBrains+Mono:wght@400;500&display=swap');

footer, .built-with { display:none !important; }
html, body { overflow-x:hidden; }
.gradio-container { max-width:1560px !important; width:100% !important; margin:0 auto !important;
  padding:14px 36px 14px !important; background:#f4f1ea !important; color:#17191c;
  box-sizing:border-box; }
.gradio-container .gap, .gradio-container .form { gap:12px !important; }

/* remove Gradio's extra padding so everything shares one left edge */
.block, .html-container, .prose { padding:0 !important; margin:0 !important;
  max-width:none !important; border:none !important; }

/* header */
.mast { display:flex; justify-content:space-between; align-items:flex-end; gap:20px;
  padding-bottom:10px; border-bottom:2px solid #17191c; }
.brand { font-family:'Newsreader',serif; font-size:2.1rem; font-weight:600; line-height:1.1; color:#17191c !important; }
.sub { color:#4b4e53 !important; font-size:1rem; margin-top:4px; }
.links { display:flex; gap:18px; align-items:center; font-size:.9rem; color:#4b4e53 !important; white-space:nowrap; }
.links a { color:#17191c !important; font-weight:600; text-decoration:none; border-bottom:2px solid #17191c; }

.eyebrow { font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; font-weight:700; color:#5a5d62 !important; }

/* input */
#msg textarea { height:max(150px, calc(100vh - 420px)) !important; font-size:1.3rem !important;
  line-height:1.5 !important; color:#17191c !important; background:#ffffff !important;
  border:2px solid #bfb8a6 !important; border-radius:8px !important; padding:14px 16px !important;
  resize:none !important; }
#msg textarea::placeholder { color:#8a867a !important; }
#msg textarea:focus { border-color:#17191c !important; box-shadow:none !important; }
#go { height:52px; font-size:1.05rem !important; font-weight:600 !important; border-radius:8px !important; }
#clr { height:52px; font-size:1.05rem !important; border-radius:8px !important;
  background:#ffffff !important; color:#17191c !important; border:2px solid #bfb8a6 !important; }
.chips { display:flex !important; flex-wrap:wrap !important; gap:8px !important; }
.chips button.chip { flex:0 1 auto !important; width:auto !important; min-width:0 !important;
  max-width:100% !important; white-space:normal !important; text-align:left !important;
  background:#ffffff !important; color:#17191c !important; border:1.5px solid #bfb8a6 !important;
  border-radius:999px !important; padding:6px 14px !important; font-size:.9rem !important; font-weight:500 !important; }
.chips button.chip:hover { border-color:#17191c !important; background:#ece7da !important; }

/* result panel */
.panel { background:#17191c; border-radius:12px; padding:22px 30px; box-sizing:border-box;
  min-height:calc(100vh - 175px); display:flex; flex-direction:column; width:100%; }
.panel .eyebrow { color:#a9a597 !important; }
.hint { color:#f4f1ea !important; font-size:1.3rem; margin-top:18px; line-height:1.5; }
.hint.small { color:#a9a597 !important; font-size:1rem; margin-top:10px; }
.panel b, .panel strong { color:#ffffff !important; }
.topline { display:flex; justify-content:space-between; align-items:center; gap:10px; }
.pill { display:flex; align-items:center; gap:8px; font-size:.9rem; font-weight:700; white-space:nowrap; }
.pill i { width:10px; height:10px; border-radius:50%; background:currentColor; display:inline-block; }
.pill.answered { color:#5ee0a0 !important; } .pill.unsure { color:#ffc24d !important; }
.pill.out_of_scope { color:#ff8d7a !important; }
.intent { font-family:'Newsreader',serif; font-size:clamp(2rem, 4vw, 3.2rem); font-weight:600;
  line-height:1.1; margin-top:14px; color:#ffffff !important; overflow-wrap:anywhere; }
.code { font-family:'JetBrains Mono',monospace; font-size:.95rem; color:#a9a597 !important;
  margin-top:6px; overflow-wrap:anywhere; }

/* metric tiles */
.metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:22px; }
.m { background:#23262b; border-radius:10px; padding:14px 16px; display:flex; flex-direction:column; min-width:0; }
.m b { font-family:'Newsreader',serif; font-size:2.2rem; font-weight:600; line-height:1; color:#ffffff !important; }
.m span { font-size:.85rem; color:#b9b5a8 !important; margin-top:6px; }
.bar { height:5px; background:#3a3d42; border-radius:3px; margin-top:10px; overflow:hidden; }
.bar i { display:block; height:100%; background:#f4f1ea; }
.panel.answered .bar i { background:#5ee0a0; }
.panel.unsure .bar i { background:#ffc24d; }
.panel.out_of_scope .bar i { background:#ff8d7a; }

.gap-top { margin-top:24px; padding-top:16px; border-top:1px solid #34373c; }
.reply { background:#23262b; border-radius:8px; padding:16px 18px; margin-top:10px;
  font-size:1.3rem; line-height:1.45; color:#ffffff !important; overflow-wrap:anywhere; }
.seenbox { margin-top:auto; padding-top:14px; font-family:'JetBrains Mono',monospace;
  font-size:.85rem; color:#d6d2c6 !important; overflow-wrap:anywhere; }

/* mobile: must stay last so it overrides the desktop rules */
@media (max-width:800px) {
  .gradio-container { padding:10px 10px 20px !important; }
  .mast { flex-direction:column; align-items:flex-start; gap:8px; }
  .brand { font-size:1.6rem; }
  .sub { font-size:.9rem; }
  .links { flex-wrap:wrap; white-space:normal; gap:12px; }

  #msg textarea { height:120px !important; font-size:16px !important; }  /* 16px stops iOS zoom */
  #btnrow { flex-wrap:nowrap !important; }
  #btnrow > * { min-width:0 !important; }
  #go, #clr { height:48px; }
  .chips button.chip { font-size:.85rem !important; padding:8px 12px !important; }

  .panel { min-height:0; padding:18px 16px; }
  .intent { font-size:2rem; }
  .code { font-size:.85rem; }
  .metrics { gap:8px; margin-top:16px; }
  .m { padding:10px; }
  .m b { font-size:1.5rem; }
  .m span { font-size:.72rem; }
  .reply { font-size:1.1rem; padding:14px; }
  .seenbox { margin-top:16px; }
}
"""

EXAMPLES = [
    "My card has not arrived yet",
    "I want to cancel my payment",
    "I lost my phone , what I do now ?",
    "What's the weather like today?",
    "I was charged twice for the same purchase",
]

# ---------------------------------------------------------------------- UI
with gr.Blocks(theme=theme, css=CSS, js=FORCE_LIGHT, title="Banking Intent Classifier") as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=300):
            gr.HTML('<div class="eyebrow">Customer message</div>')
            box = gr.Textbox(
                lines=4, max_lines=40, show_label=False, container=False, elem_id="msg",
                placeholder="e.g. My card has not arrived yet",
            )
            with gr.Row(elem_id="btnrow"):
                run = gr.Button("Classify", variant="primary", scale=3, min_width=0, elem_id="go")
                clear = gr.Button("Clear", scale=1, min_width=0, elem_id="clr")
            gr.HTML('<div class="eyebrow">Try an example</div>')
            with gr.Row(elem_classes="chips"):
                chips = [gr.Button(e, size="sm", min_width=0, elem_classes="chip") for e in EXAMPLES]

        with gr.Column(scale=6, min_width=300):
            result = gr.HTML(idle_html(), elem_id="result")

    run.click(classify, box, result).then(None, None, None, js=SCROLL)
    box.submit(classify, box, result).then(None, None, None, js=SCROLL)
    clear.click(lambda: ("", idle_html()), None, [box, result])
    for chip, ex in zip(chips, EXAMPLES):
        chip.click(lambda ex=ex: ex, None, box).then(classify, box, result).then(None, None, None, js=SCROLL)



if __name__ == "__main__":
    demo.queue(max_size=8).launch(
        share=True,
        server_name="0.0.0.0",
    )
