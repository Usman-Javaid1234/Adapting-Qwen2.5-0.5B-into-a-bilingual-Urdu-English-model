#!/usr/bin/env python3
"""
Live demo: a bilingual (Urdu / English) chat interface for the trained models (Gradio).

  python app.py                              # opens http://127.0.0.1:7860 in the browser
  python app.py --share                      # also a temporary public link (for the demo)
  python app.py --models ours=runs/sft_cpt sft_only=runs/sft_base instruct=Qwen/Qwen2.5-0.5B-Instruct

A drop-down switches between the models, so the audience can ask the same question to our
model and to the baselines. Answers stream token by token. Urdu is shown right-to-left and
English left-to-right automatically (each message picks its direction from its own text).
The chat format and system prompt are exactly the ones used in training (chat_format.py).
"""
import argparse
import os
import threading

import torch

from chat_format import SYSTEM_PROMPT, render_prompt, stop_token_ids
from model_utils import load_model, parse_models

DEFAULT_MODELS = ["CPT + SFT (ours)=runs/sft_cpt", "SFT only=runs/sft_base",
                  "Qwen2.5-0.5B-Instruct=Qwen/Qwen2.5-0.5B-Instruct"]
EXAMPLES = [
    "پاکستان کا دارالحکومت کون سا شہر ہے؟",
    "صحت مند رہنے کے لیے تین مشورے دیں۔",
    "اس جملے کا انگریزی میں ترجمہ کریں: مجھے کتابیں پڑھنا پسند ہے۔",
    "Translate into Urdu: Education is the key to success.",
    "What are three benefits of drinking water?",
    "علامہ اقبال کون تھے؟ مختصر جواب دیں۔",
]
CSS = """
.message, .message * { unicode-bidi: plaintext; text-align: start; }
textarea { unicode-bidi: plaintext; }
"""

_cache, _lock = {}, threading.Lock()


def get_model(path):
    """Load a model once and keep it (0.5B models: a few fit in 8 GB together)."""
    with _lock:
        if path not in _cache:
            _cache[path] = load_model(path)
        return _cache[path]


def as_text(content):
    """Gradio message content can be a string or a list of parts; keep the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(as_text(c) for c in content)
    if isinstance(content, dict):
        return content.get("text") or content.get("value") or ""
    return str(content)


def history_to_messages(history, message, max_turns=6):
    msgs = [{"role": h["role"], "content": as_text(h["content"])} for h in history
            if h.get("role") in ("user", "assistant")]
    msgs = msgs[-2 * max_turns:]                 # keep the prompt short (0.5B, 1k-token training)
    msgs.append({"role": "user", "content": as_text(message)})
    return msgs


def stream_answer(path, message, history, max_new_tokens=256, temperature=0.0, rep_penalty=1.1):
    """Yield the growing answer text while the model generates it."""
    from transformers import TextIteratorStreamer
    model, tok = get_model(path)
    text = render_prompt(history_to_messages(history, message))
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    stops = stop_token_ids(tok)
    kw = dict(**enc, streamer=streamer, max_new_tokens=int(max_new_tokens),
              repetition_penalty=float(rep_penalty), eos_token_id=stops, pad_token_id=stops[1])
    if temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=0.9)
    else:
        kw.update(do_sample=False)
    thread = threading.Thread(target=lambda: model.generate(**kw))
    thread.start()
    out = ""
    for piece in streamer:
        out += piece
        yield out
    thread.join()


def build_app(models):
    import gradio as gr
    names = [n for n, _ in models]
    paths = dict(models)

    def respond(message, history, model_name, max_new_tokens, temperature, rep_penalty):
        yield from stream_answer(paths[model_name], message, history, max_new_tokens, temperature, rep_penalty)

    with gr.Blocks(title="Urdu-English mini assistant") as demo:
        gr.Markdown("## اردو / English mini assistant\nQwen2.5-0.5B adapted to Urdu with continual "
                    "pre-training (CPT) and supervised fine-tuning (SFT). CS 417 semester project.")
        with gr.Row():
            model_dd = gr.Dropdown(names, value=names[0], label="Model")
            max_new = gr.Slider(32, 512, value=256, step=16, label="Max new tokens")
            temp = gr.Slider(0.0, 1.2, value=0.0, step=0.1, label="Temperature (0 = greedy)")
            rep = gr.Slider(1.0, 1.5, value=1.1, step=0.05, label="Repetition penalty")
        gr.ChatInterface(fn=respond, additional_inputs=[model_dd, max_new, temp, rep],
                         examples=[[e] for e in EXAMPLES], cache_examples=False,
                         chatbot=gr.Chatbot(height=480, render_markdown=True))
        gr.Markdown(f"<small>System prompt: {SYSTEM_PROMPT}</small>")
    return demo, CSS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, help="'display name=path' ...")
    ap.add_argument("--share", action="store_true", help="create a temporary public link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    models = [(n, p) for n, p in parse_models(a.models) if p.startswith("Qwen/") or os.path.exists(p)]
    if not models:
        raise SystemExit("none of the models exist yet: train them first or pass --models")
    print("models:", ", ".join(n for n, _ in models))
    get_model(models[0][1])                      # load the default model before the page opens
    demo, css = build_app(models)
    demo.queue().launch(server_port=a.port, share=a.share, inbrowser=True, css=css)


if __name__ == "__main__":
    main()
