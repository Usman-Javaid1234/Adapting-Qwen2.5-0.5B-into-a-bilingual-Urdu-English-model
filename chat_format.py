"""
The one chat format used everywhere: SFT training, generation for evaluation, and the demo.

ChatML, the format Qwen2.5 already knows (<|im_start|> / <|im_end|> are tokens of its
vocabulary):

  <|im_start|>system
  {SYSTEM_PROMPT}<|im_end|>
  <|im_start|>user
  {question}<|im_end|>
  <|im_start|>assistant
  {answer}<|im_end|>

All models (base, Instruct, ours) get the same system prompt at evaluation, so the comparison
is fair. In training, only the answer tokens and the closing <|im_end|> count in the loss.
"""
import re

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
SYSTEM_PROMPT = ("You are a helpful assistant who speaks Urdu and English. Reply in the "
                 "language the user writes in, unless the user asks for another language.")

URDU_LETTER = re.compile(r"[ؠ-يٮ-ۓەۺ-ۿݐ-ݿ]")
ANY_LETTER = re.compile(r"[^\W\d_]")


def urdu_share(text):
    """Fraction of letters that are Urdu-script letters (None if there are no letters)."""
    total = len(ANY_LETTER.findall(text))
    return None if total == 0 else len(URDU_LETTER.findall(text)) / total


def detect_lang(text, threshold=0.5):
    s = urdu_share(text)
    return None if s is None else ("ur" if s >= threshold else "en")


def render_prompt(messages, system=SYSTEM_PROMPT):
    """Text up to and including '<|im_start|>assistant\\n' (for generation).
    messages: [{'role': 'user'|'assistant', 'content': ...}, ...] ending with a user turn."""
    parts = [f"{IM_START}system\n{system}{IM_END}\n"] if system else []
    for m in messages:
        parts.append(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n")
    parts.append(f"{IM_START}assistant\n")
    return "".join(parts)


def encode_for_training(tok, messages, system=SYSTEM_PROMPT):
    """Token IDs and labels for one conversation. Labels are -100 except on assistant
    answers and their closing <|im_end|>. Segments are tokenized separately, so the label
    boundary is exact."""
    ids, labels = [], []

    def add(text, train):
        t = tok(text, add_special_tokens=False)["input_ids"]
        ids.extend(t)
        labels.extend(t if train else [-100] * len(t))

    if system:
        add(f"{IM_START}system\n{system}{IM_END}\n", False)
    for m in messages:
        if m["role"] == "assistant":
            add(f"{IM_START}assistant\n", False)
            add(f"{m['content']}{IM_END}", True)
            add("\n", False)
        else:
            add(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n", False)
    return ids, labels


def stop_token_ids(tok):
    """Generation stops at <|im_end|> (end of the answer) or <|endoftext|>."""
    return [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids("<|endoftext|>")]
