#!/usr/bin/env python3
"""
Stage 4b: build the evaluation prompts (kept out of training).

data/eval/eval_prompts.jsonl  60 prompts for the LLM judge:
  task           Urdu (10 each)                              English (10 each)
  qa             large-traversaal/urdu-instruct TEST split   EN_QA below (edit freely)
  summarization  passages from your own data/corpus/test.txt XL-Sum english, test split
  translation    FLORES+ devtest, Urdu -> English            FLORES+ devtest, English -> Urdu
data/eval/flores_chrf.jsonl   --chrf-n sentences per direction (different from the judged
                              ones) for chrF, an automatic translation score

"lang" is the language of the prompt; "expected_lang" is the language the answer should be
in (the same, except for translation, where it is the target language).

FLORES+ is gated: accept its terms on huggingface.co and log in once (huggingface-cli login).
It is never copied anywhere except data/eval on your own disk (please don't commit it).

  python make_eval_set.py
"""
import argparse
import json
import os
import random

from chat_format import detect_lang
from text_clean import clean_english, clean_urdu

# Ten English questions with short reference answers. Edit or replace them if you like.
EN_QA = [
    ("What is the boiling point of water at sea level in degrees Celsius?", "100 °C."),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare."),
    ("What is the largest planet in our solar system?", "Jupiter."),
    ("In two sentences, explain why the sky looks blue during the day.",
     "Sunlight is scattered by the molecules of the air, and shorter (blue) wavelengths are "
     "scattered much more than longer (red) ones (Rayleigh scattering). So blue light reaches "
     "our eyes from every direction of the sky."),
    ("What is the capital city of Japan?", "Tokyo."),
    ("What is the name of the process by which plants make food using sunlight?", "Photosynthesis."),
    ("A train travels 120 km in 2 hours. What is its average speed?", "60 km per hour."),
    ("What does CPU stand for in computing?", "Central Processing Unit."),
    ("Give two differences between a virus and a bacterium.",
     "Bacteria are single living cells that can reproduce on their own; viruses can only "
     "reproduce inside a host cell. Bacteria can be treated with antibiotics; viruses cannot. "
     "Viruses are also much smaller."),
    ("Which gas do humans breathe out that plants take in for photosynthesis?", "Carbon dioxide (CO2)."),
]

UR_SUMMARY_PROMPT = "درج ذیل متن کا مختصر خلاصہ دو یا تین جملوں میں لکھیں۔\n\n{text}"
EN_SUMMARY_PROMPT = "Summarize the following article in one or two sentences.\n\n{text}"
EN_TO_UR_PROMPT = "Translate the following sentence into Urdu:\n\n{text}"
UR_TO_EN_PROMPT = "درج ذیل جملے کا انگریزی میں ترجمہ کریں:\n\n{text}"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_source(name, fixtures):
    """Rows of one source. --fixtures DIR reads DIR/<name>.jsonl instead (tests)."""
    if fixtures:
        return load_jsonl(os.path.join(fixtures, f"{name}.jsonl"))
    from datasets import load_dataset
    if name == "urdu_instruct_test":
        return list(load_dataset("large-traversaal/urdu-instruct", split="test"))
    if name == "xlsum_en_test":
        from prepare_sft import load_xlsum
        return load_xlsum("english", "test")
    if name in ("flores_eng", "flores_urd"):
        cfg = "eng_Latn" if name == "flores_eng" else "urd_Arab"
        return list(load_dataset("openlanguagedata/flores_plus", cfg, split="devtest"))
    raise ValueError(name)


def pick(rng, rows, k, what):
    if len(rows) < k:
        raise SystemExit(f"only {len(rows)} usable candidates for {what}, need {k}")
    return rng.sample(rows, k)


def corpus_docs(path):
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.rstrip("\n") == "<|endoftext|>":
                if buf:
                    yield "".join(buf).strip()
                buf = []
            else:
                buf.append(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-txt", default=os.path.join("data", "corpus", "test.txt"))
    ap.add_argument("--sft-train", default=os.path.join("data", "sft", "train.jsonl"))
    ap.add_argument("--out", default=os.path.join("data", "eval"))
    ap.add_argument("--per-cell", type=int, default=10, help="prompts per task and language")
    ap.add_argument("--chrf-n", type=int, default=100, help="FLORES sentences per direction for chrF")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fixtures", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    k = a.per_cell
    norm = lambda t: " ".join(t.split()).lower()
    train_prompts = set()
    if os.path.exists(a.sft_train):          # never evaluate on a prompt the model trained on
        train_prompts = {norm(e["messages"][0]["content"]) for e in load_jsonl(a.sft_train)}
    os.makedirs(a.out, exist_ok=True)
    items = []

    def add(task, lang, prompt, reference, source, expected=None):
        items.append({"id": f"{task}-{lang}-{sum(1 for i in items if i['task'] == task and i['lang'] == lang):02d}",
                      "task": task, "lang": lang, "expected_lang": expected or lang,
                      "prompt": prompt, "reference": reference, "source": source})

    # ---- QA --------------------------------------------------------------------------------
    rows = [r for r in load_source("urdu_instruct_test", a.fixtures)
            if (r.get("category") or "").lower() == "qa" and len(r.get("output") or "") < 600]
    rows = [r for r in rows if detect_lang(r["instruction"]) == "ur"
            and norm(clean_urdu(r["instruction"])) not in train_prompts]
    for r in pick(rng, rows, k, 'Urdu QA (urdu-instruct test, not in the SFT data)'):
        add("qa", "ur", clean_urdu(r["instruction"]), clean_urdu(r["output"]), "urdu-instruct test")
    for q, ans in EN_QA[:k]:
        add("qa", "en", q, ans, "written by the group")

    # ---- summarization -----------------------------------------------------------------------
    docs = [d for d in corpus_docs(a.test_txt) if 120 <= len(d.split()) <= 260]
    for d in pick(rng, docs, k, 'Urdu summarization (test.txt documents of 120-260 words)'):
        add("summarization", "ur", UR_SUMMARY_PROMPT.format(text=clean_urdu(d)), "", "own test.txt")
    xs = [r for r in load_source("xlsum_en_test", a.fixtures) if 120 <= len(r["text"].split()) <= 300]
    for r in pick(rng, xs, k, 'English summarization (XL-Sum articles of 120-300 words)'):
        add("summarization", "en", EN_SUMMARY_PROMPT.format(text=clean_english(r["text"])),
            clean_english(r["summary"]), "XL-Sum english test")

    # ---- translation (FLORES+ devtest, aligned by id) ----------------------------------------
    eng = {r["id"]: r["text"] for r in load_source("flores_eng", a.fixtures)}
    urd = {r["id"]: r["text"] for r in load_source("flores_urd", a.fixtures)}
    ids = sorted(set(eng) & set(urd), key=lambda x: int(x) if str(x).isdigit() else str(x))
    rng.shuffle(ids)
    need = 2 * k + 2 * a.chrf_n
    if len(ids) < need:
        raise SystemExit(f"FLORES+ has {len(ids)} aligned sentences, need {need}: lower --chrf-n")
    j_en2ur, j_ur2en = ids[:k], ids[k:2 * k]
    c_en2ur, c_ur2en = ids[2 * k:2 * k + a.chrf_n], ids[2 * k + a.chrf_n:need]
    for i in j_ur2en:
        add("translation", "ur", UR_TO_EN_PROMPT.format(text=clean_urdu(urd[i])), eng[i], "FLORES+ devtest", "en")
    for i in j_en2ur:
        add("translation", "en", EN_TO_UR_PROMPT.format(text=eng[i]), clean_urdu(urd[i]), "FLORES+ devtest", "ur")

    with open(os.path.join(a.out, "eval_prompts.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    chrf = []
    for i in c_en2ur:
        chrf.append({"id": f"chrf-en2ur-{i}", "direction": "en2ur", "expected_lang": "ur",
                     "prompt": EN_TO_UR_PROMPT.format(text=eng[i]), "source_text": eng[i],
                     "reference": clean_urdu(urd[i])})
    for i in c_ur2en:
        chrf.append({"id": f"chrf-ur2en-{i}", "direction": "ur2en", "expected_lang": "en",
                     "prompt": UR_TO_EN_PROMPT.format(text=clean_urdu(urd[i])),
                     "source_text": clean_urdu(urd[i]), "reference": eng[i]})
    with open(os.path.join(a.out, "flores_chrf.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for it in chrf:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    # ---- leakage check against the SFT training prompts ----------------------------------------
    overlap = "n/a (no SFT data found)"
    if train_prompts:
        hits = [it["id"] for it in items + chrf if norm(it["prompt"]) in train_prompts]
        overlap = len(hits)
        if hits:
            print(f"WARNING: these prompts are also in the SFT data: {hits[:10]}")
    counts = {}
    for it in items:
        counts[(it["task"], it["lang"])] = counts.get((it["task"], it["lang"]), 0) + 1
    print("judged prompts:", {f"{t}/{l}": n for (t, l), n in counts.items()}, f"= {len(items)}")
    print(f"chrF set: {len(chrf)} sentences ({a.chrf_n} per direction)")
    print(f"prompts that also appear in the SFT training data: {overlap}")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
