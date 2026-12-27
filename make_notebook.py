#!/usr/bin/env python3
"""Writes analysis.ipynb (run once; the notebook itself is what you open in Jupyter/VS Code)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# CS 417 semester project: analysis

Reads what the scripts wrote (`runs/*/metrics.jsonl`, `results/*.json|csv`,
`results/generations/*.jsonl`) and makes every figure and table for the report.
Each section skips itself if its input does not exist yet, so the notebook can be run at
any stage. Figures go to `results/figures/` (PNG, 200 dpi); all tables are also collected
in `results/report_tables.md` at the end.

| Section | Question |
|---|---|
| 1 | CPT loss curves (training, Urdu and English validation) |
| 2 | **Q1**: does more Urdu help Urdu and hurt English? (perplexity) |
| 3 | SFT loss curves |
| 4 | **Q2**: CPT→SFT vs SFT only vs baselines (LLM judge + paired test) |
| 4b | Do two judges (Gemini 4 Hydrogen, Gemini 3.6 Flash) agree? |
| 5 | Automatic metrics (chrF, language match, code-switching, stopping) |
| 6 | Judge vs human agreement |
| 7 | Failure cases (for the qualitative section) |
""")

code(r'''
import glob, json, math, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

RUNS, RESULTS = "runs", "results"
FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)

# Categorical colours in a fixed order (validated palette); every entity keeps its colour.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY = "#666666"
MODELS = ["sft_cpt", "sft_base", "instruct", "base"]
MODEL_LABEL = {"sft_cpt": "CPT → SFT (ours)", "sft_base": "SFT only", "instruct": "Qwen2.5-0.5B-Instruct",
               "base": "Qwen2.5-0.5B (base)"}
MODEL_COLOR = {m: C[i] for i, m in enumerate(MODELS)}
LANG_COLOR = {"Urdu": C[0], "English": C[1]}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#333333", "xtick.color": "#555555",
    "ytick.color": "#555555", "lines.linewidth": 2, "legend.frameon": False,
})

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    print("saved", os.path.join(FIG, name))

def md_table(df, floatfmt="{:.2f}"):
    """DataFrame -> Markdown table (no extra packages)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for idx, row in df.iterrows():
        def f(v):
            if isinstance(v, (float, np.floating)):
                if pd.isna(v): return "–"
                return str(int(v)) if float(v).is_integer() and abs(v) >= 1 else floatfmt.format(v)
            return str(v)
        vals = [f(v) for v in row]
        out.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(out)

def label_bars(ax, bars, fmt="{:.2f}"):
    for b in bars:
        h = b.get_height()
        if not np.isnan(h):
            ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8, color="#333333")

def run_cfg(d):
    p = os.path.join(d, "run_config.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

REPORT = []   # (title, markdown) pairs written to results/report_tables.md at the end
print("ready")
''')

md("## 1. CPT loss curves")
code(r'''
cpt_runs = sorted(d for d in glob.glob(os.path.join(RUNS, "cpt_*"))
                  if "quick" not in d and os.path.exists(os.path.join(d, "metrics.jsonl")))
def cpt_label(d):
    c = run_cfg(d)
    if not c: return os.path.basename(d)
    u = round(100 * c["urdu_frac"])
    return f"{u}/{100 - u} Ur/En, {c['tokens'] / 1e6:g}M" + (" (full FT)" if c.get("full") else "")
RUN_COLOR = {d: C[i] for i, d in enumerate(cpt_runs[:8])}     # >8 runs would need folding

if not cpt_runs:
    print("no CPT runs with metrics yet")
else:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=False)
    for d in cpt_runs[:8]:
        m = pd.DataFrame(read_jsonl(os.path.join(d, "metrics.jsonl")))
        col, lab = RUN_COLOR[d], cpt_label(d)
        if "loss" in m:
            tr = m.dropna(subset=["loss"])
            axes[0].plot(tr.tokens_seen / 1e6, tr.loss.rolling(5, min_periods=1).mean(), color=col, label=lab)
        for ax, key in ((axes[1], "eval_urdu_loss"), (axes[2], "eval_english_loss")):
            if key in m:
                ev = m.dropna(subset=[key]).drop_duplicates("step", keep="last")
                ax.plot(ev.tokens_seen / 1e6, ev[key], color=col, marker="o", markersize=5, label=lab)
    for ax, t in zip(axes, ("Training loss (5-step moving average)", "Urdu validation loss", "English validation loss")):
        ax.set_title(t); ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("loss (nats/token)")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); save(fig, "cpt_loss_curves.png"); plt.show()
''')

md("""
## 2. Q1: Urdu share vs Urdu and English perplexity

`results/ppl.json` from `eval_ppl.py`. Lower is better. The ablation runs differ **only** in
the Urdu/English ratio (same token budget, same Urdu blocks), so differences come from the
ratio. Step 0 of every run (base model) is the "before CPT" point.
""")
code(r'''
ppl_path = os.path.join(RESULTS, "ppl.json")
if not os.path.exists(ppl_path):
    print("run eval_ppl.py first")
else:
    ppl = json.load(open(ppl_path, encoding="utf-8"))
    rows = []
    for name, r in ppl.items():
        c = run_cfg(os.path.join(RUNS, name))
        rows.append({"model": name, "Urdu share": (round(100 * c["urdu_frac"]) if c else None),
                     "tokens (M)": (c["tokens"] / 1e6 if c else None),
                     "Urdu PPL": r["urdu"]["ppl"], "Urdu BPB": r["urdu"]["bpb"],
                     "English PPL": r["english"]["ppl"], "English BPB": r["english"]["bpb"]})
    df_ppl = pd.DataFrame(rows).set_index("model")
    if "base" in df_ppl.index:
        for lang in ("Urdu", "English"):
            df_ppl[f"Δ {lang} PPL %"] = 100 * (df_ppl[f"{lang} PPL"] / df_ppl.loc["base", f"{lang} PPL"] - 1)
            df_ppl.loc["base", f"Δ {lang} PPL %"] = np.nan
    display(df_ppl.round(3))
    REPORT.append(("Perplexity (Q1, before/after CPT)", md_table(df_ppl.round(3))))

    # trade-off: English PPL (x) vs Urdu PPL (y); lower-left is better
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for name, r in df_ppl.iterrows():
        d = os.path.join(RUNS, name)
        if name == "base":
            ax.scatter(r["English PPL"], r["Urdu PPL"], s=90, marker="X", color=GREY, zorder=3)
            ax.annotate("base (before CPT)", (r["English PPL"], r["Urdu PPL"]), xytext=(6, 6),
                        textcoords="offset points", fontsize=9)
        elif d in RUN_COLOR:
            ax.scatter(r["English PPL"], r["Urdu PPL"], s=70, color=RUN_COLOR[d], edgecolor="white",
                       linewidth=2, zorder=3)
            ax.annotate(cpt_label(d), (r["English PPL"], r["Urdu PPL"]), xytext=(6, -12),
                        textcoords="offset points", fontsize=9)
    ax.set_xlabel("English perplexity (lower = less forgetting)")
    ax.set_ylabel("Urdu perplexity (lower = better Urdu)")
    ax.set_title("Q1: Urdu gain vs English forgetting")
    fig.tight_layout(); save(fig, "q1_tradeoff.png"); plt.show()

    if "base" in df_ppl.index and len(df_ppl) > 1:
        sub = df_ppl.drop(index="base")
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(sub)), 4))
        x, w = np.arange(len(sub)), 0.36
        b1 = ax.bar(x - w / 2 - 0.01, sub["Δ Urdu PPL %"], w, color=LANG_COLOR["Urdu"], label="Urdu")
        b2 = ax.bar(x + w / 2 + 0.01, sub["Δ English PPL %"], w, color=LANG_COLOR["English"], label="English")
        label_bars(ax, b1, "{:+.1f}%"); label_bars(ax, b2, "{:+.1f}%")
        ax.axhline(0, color="#999999", linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels([cpt_label(os.path.join(RUNS, n)) for n in sub.index], fontsize=8)
        ax.set_ylabel("perplexity change vs base (%)"); ax.legend()
        ax.set_title("Change in perplexity after CPT (negative = better)")
        fig.tight_layout(); save(fig, "q1_ppl_change.png"); plt.show()
''')

md("## 3. SFT loss curves")
code(r'''
sft_runs = sorted(d for d in glob.glob(os.path.join(RUNS, "sft_*"))
                  if "quick" not in d and os.path.exists(os.path.join(d, "metrics.jsonl")))
if not sft_runs:
    print("no SFT runs yet")
else:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for d in sft_runs:
        name = os.path.basename(d)
        col = MODEL_COLOR.get(name, GREY)
        m = pd.DataFrame(read_jsonl(os.path.join(d, "metrics.jsonl")))
        lab = MODEL_LABEL.get(name, name)
        if "loss" in m:
            tr = m.dropna(subset=["loss"])
            axes[0].plot(tr.step, tr.loss.rolling(5, min_periods=1).mean(), color=col, label=lab)
        if "eval_loss" in m:
            ev = m.dropna(subset=["eval_loss"]).drop_duplicates("step", keep="last")
            axes[1].plot(ev.step, ev.eval_loss, color=col, marker="o", markersize=5, label=lab)
    axes[0].set_title("SFT training loss (answer tokens, moving average)")
    axes[1].set_title("SFT validation loss")
    for ax in axes: ax.set_xlabel("optimizer step"); ax.set_ylabel("loss")
    axes[0].legend()
    fig.tight_layout(); save(fig, "sft_loss_curves.png"); plt.show()
''')

md("""
## 4. Q2: LLM-as-judge (does CPT→SFT beat SFT alone?)

`results/judge_scores.csv` from `judge.py`: every answer scored 1-5 on correctness, fluency
and language, models shown blind and in random order. The paired test compares
CPT→SFT with SFT-only **on the same prompts** (wins / ties / losses on the overall score,
two-sided sign test).
""")
code(r'''
MAIN_JUDGE = "gemini-4-hydrogen"      # the judge used for the main results
js_path = os.path.join(RESULTS, f"judge_scores_{MAIN_JUDGE}.csv")
if not os.path.exists(js_path):
    js_path = os.path.join(RESULTS, "judge_scores.csv")
if not os.path.exists(js_path):
    print("run judge.py first")
else:
    js = pd.read_csv(js_path)
    n_judged = js.prompt_id.nunique()
    print(f"judge scores from {os.path.basename(js_path)}: {n_judged} prompts"
          + ("" if n_judged == 60 else "  (PARTIAL: rerun judge.py after the quota resets)"))
    present = [m for m in MODELS if m in js.model.unique()] + sorted(set(js.model) - set(MODELS))
    crit = ["correctness", "fluency", "language", "overall"]
    summary = js.groupby("model")[crit].mean().reindex(present)
    summary.index = [MODEL_LABEL.get(m, m) for m in summary.index]
    summary.index.name = "model"
    display(summary.round(2))
    REPORT.append(("LLM-as-judge: mean scores (1-5)", md_table(summary)))

    js["cell"] = js.task + " / " + js.lang.map({"ur": "Urdu prompt", "en": "English prompt"})
    cells = js.pivot_table(index="model", columns="cell", values="overall", aggfunc="mean").reindex(present)
    cells.index = [MODEL_LABEL.get(m, m) for m in cells.index]; cells.index.name = "model"
    display(cells.round(2))
    REPORT.append(("LLM-as-judge: overall score per task and prompt language", md_table(cells)))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, k = np.arange(len(crit)), len(present)
    w = 0.8 / k
    for i, m in enumerate(present):
        vals = js[js.model == m][crit].mean().values
        bars = ax.bar(x + (i - (k - 1) / 2) * w, vals, w - 0.02, color=MODEL_COLOR.get(m, GREY),
                      label=MODEL_LABEL.get(m, m))
        label_bars(ax, bars)
    ax.set_xticks(x); ax.set_xticklabels(crit); ax.set_ylim(0, 5.4); ax.set_ylabel("mean judge score (1-5)")
    ax.set_title(f"LLM-as-judge scores ({MAIN_JUDGE}, {n_judged} bilingual prompts)"); ax.legend(ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout(); save(fig, "q2_judge_scores.png"); plt.show()

    tasks = ["qa", "summarization", "translation"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, t in zip(axes, tasks):
        sub = js[js.task == t]
        x = np.arange(2)
        for i, m in enumerate(present):
            vals = [sub[(sub.model == m) & (sub.lang == l)].overall.mean() for l in ("ur", "en")]
            bars = ax.bar(x + (i - (k - 1) / 2) * w, vals, w - 0.02, color=MODEL_COLOR.get(m, GREY),
                          label=MODEL_LABEL.get(m, m))
            label_bars(ax, bars, "{:.1f}")
        names = ["Urdu → English", "English → Urdu"] if t == "translation" else ["Urdu prompts", "English prompts"]
        ax.set_xticks(x); ax.set_xticklabels(names); ax.set_title(t); ax.set_ylim(0, 5.4)
    axes[0].set_ylabel("overall judge score (1-5)"); axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout(); save(fig, "q2_judge_by_task.png"); plt.show()

    def sign_test(wins, losses):
        n = wins + losses
        if n == 0: return float("nan")
        k_ = min(wins, losses)
        p = sum(math.comb(n, i) for i in range(0, k_ + 1)) / 2 ** n
        return min(1.0, 2 * p)
    pairs = []
    for a_, b_ in (("sft_cpt", "sft_base"), ("sft_cpt", "instruct"), ("sft_base", "base")):
        if a_ in present and b_ in present:
            pa = js[js.model == a_].set_index("prompt_id").overall
            pb = js[js.model == b_].set_index("prompt_id").overall
            diff = (pa - pb).dropna()
            for scope, d in (("all", diff), ("Urdu prompts", diff[[i for i in diff.index if "-ur-" in i]]),
                             ("English prompts", diff[[i for i in diff.index if "-en-" in i]])):
                w_, t_, l_ = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
                pairs.append({"comparison": f"{MODEL_LABEL[a_]} vs {MODEL_LABEL[b_]}", "prompts": scope,
                              "wins": w_, "ties": t_, "losses": l_, "mean difference": round(d.mean(), 3),
                              "sign test p": round(sign_test(w_, l_), 4)})
    if pairs:
        df_pairs = pd.DataFrame(pairs).set_index("comparison")
        display(df_pairs)
        REPORT.append(("Paired comparison on the same prompts (overall judge score)", md_table(df_pairs, "{:.3f}")))
''')

md("""
## 4b. Judge robustness: do two judges agree?

Every judge sees exactly the same prompts (same answer order and labels). Compared on the
prompts both have judged: correlation and agreement per criterion, each judge's ranking of
the models, and how often both pick the same winner between two answers to the same prompt.
If the two judges rank the models the same way, the Q2 conclusion does not depend on the
choice of judge.
""")
code(r'''
judge_files = sorted(glob.glob(os.path.join(RESULTS, "judge_scores_*.csv")))
judges = {os.path.basename(f)[len("judge_scores_"):-4]: pd.read_csv(f) for f in judge_files}
if len(judges) < 2:
    print("need results from two judges (judge.py --judge-model ...); found:", list(judges))
else:
    names_j = [MAIN_JUDGE] + [j for j in judges if j != MAIN_JUDGE] if MAIN_JUDGE in judges else list(judges)
    ja, jb = names_j[0], names_j[1]
    m = judges[ja].merge(judges[jb], on=["prompt_id", "model"], suffixes=("_a", "_b"))
    print(f"{ja} (A) vs {jb} (B): {m.prompt_id.nunique()} shared prompts, {len(m)} answers")
    rows = []
    for c in ["correctness", "fluency", "language", "overall"]:
        a_, b_ = m[f"{c}_a"].astype(float), m[f"{c}_b"].astype(float)
        exact = (a_.round() == b_.round()) if c == "overall" else (a_ == b_)
        rows.append({"criterion": c, f"mean {ja}": a_.mean(), f"mean {jb}": b_.mean(),
                     "Spearman": a_.corr(b_, method="spearman"), "exact agreement %": 100 * exact.mean(),
                     "within 1 point %": 100 * ((a_ - b_).abs() <= 1).mean()})
    df_jj = pd.DataFrame(rows).set_index("criterion")
    display(df_jj.round(3))
    agree = disagree = half = 0
    for pid, g in m.groupby("prompt_id"):
        g = g.set_index("model"); mods = list(g.index)
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                da = float(g.loc[mods[i], "overall_a"] - g.loc[mods[j], "overall_a"])
                db = float(g.loc[mods[i], "overall_b"] - g.loc[mods[j], "overall_b"])
                sa, sb = int(da > 0) - int(da < 0), int(db > 0) - int(db < 0)
                agree += sa == sb; half += (sa != sb) and (sa == 0 or sb == 0); disagree += sa * sb == -1
    tot = agree + half + disagree
    print(f"pairwise verdicts ({tot} pairs): same {100 * agree / tot:.0f}%, one says tie {100 * half / tot:.0f}%, "
          f"opposite {100 * disagree / tot:.0f}%")
    REPORT.append((f"Judge agreement: {ja} vs {jb} ({m.prompt_id.nunique()} shared prompts)", md_table(df_jj, "{:.3f}")
                   + f"\n\nPairwise verdicts: same {100 * agree / tot:.0f}%, one judge says tie {100 * half / tot:.0f}%, "
                     f"opposite {100 * disagree / tot:.0f}%."))

    # each judge's mean overall score per model, on the shared prompts only (same colours as before)
    present_j = [x for x in MODELS if x in m.model.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (suffix, jn) in zip(axes, (("a", ja), ("b", jb))):
        vals = [m[m.model == x][f"overall_{suffix}"].mean() for x in present_j]
        bars = ax.bar(range(len(present_j)), vals, 0.7, color=[MODEL_COLOR[x] for x in present_j])
        label_bars(ax, bars)
        ax.set_xticks(range(len(present_j))); ax.set_xticklabels([MODEL_LABEL[x] for x in present_j], fontsize=8, rotation=15)
        ax.set_title(f"judge: {jn}"); ax.set_ylim(0, 5.4)
    axes[0].set_ylabel(f"mean overall score ({m.prompt_id.nunique()} shared prompts)")
    fig.suptitle("Do both judges rank the models the same way?")
    fig.tight_layout(); save(fig, "judge_agreement.png"); plt.show()
''')

md("## 5. Automatic metrics: chrF, language match, code-switching, stopping")
code(r'''
am_path = os.path.join(RESULTS, "auto_metrics.json")
if not os.path.exists(am_path):
    print("run metrics.py first")
else:
    am = json.load(open(am_path, encoding="utf-8"))
    present_am = [m for m in MODELS if m in am] + sorted(set(am) - set(MODELS))
    rows = []
    for m in present_am:
        r = am[m]
        rows.append({"model": MODEL_LABEL.get(m, m), "chrF en→ur": r.get("chrf_en2ur"), "chrF ur→en": r.get("chrf_ur2en"),
                     "language match %": 100 * r.get("all", {}).get("language_match", float("nan")),
                     "code-switching % (Urdu answers)": 100 * r.get("code_switching_rate", float("nan")),
                     "stopped by itself %": 100 * r.get("all", {}).get("stop_rate", float("nan")),
                     "mean answer tokens": r.get("all", {}).get("mean_tokens")})
    df_am = pd.DataFrame(rows).set_index("model")
    display(df_am.round(1))
    REPORT.append(("Automatic metrics", md_table(df_am, "{:.1f}")))

    fig, ax = plt.subplots(figsize=(8, 4))
    x, k = np.arange(2), len(present_am)
    w = 0.8 / k
    for i, m in enumerate(present_am):
        vals = [am[m].get("chrf_en2ur") or np.nan, am[m].get("chrf_ur2en") or np.nan]
        bars = ax.bar(x + (i - (k - 1) / 2) * w, vals, w - 0.02, color=MODEL_COLOR.get(m, GREY), label=MODEL_LABEL.get(m, m))
        label_bars(ax, bars, "{:.1f}")
    ax.set_xticks(x); ax.set_xticklabels(["English → Urdu", "Urdu → English"])
    ax.set_ylabel("chrF (FLORES+ devtest)"); ax.set_title("Translation quality (chrF, higher is better)")
    ax.legend(fontsize=8)
    fig.tight_layout(); save(fig, "chrf.png"); plt.show()
''')

md("""
## 6. Judge vs human agreement

Fill in `results/human_rating_sheet.csv` (made by `judge.py --export-human 20`) without
looking at `human_rating_key.csv`, then run this cell. Reports Spearman correlation, exact
agreement and agreement within 1 point, per criterion.
""")
code(r'''
sheet, key = os.path.join(RESULTS, "human_rating_sheet.csv"), os.path.join(RESULTS, "human_rating_key.csv")
if not (os.path.exists(sheet) and os.path.exists(key) and os.path.exists(js_path)):
    print("no human rating sheet (or judge scores) yet")
else:
    hs = pd.read_csv(sheet, encoding="utf-8-sig").merge(pd.read_csv(key), on="item")
    hs = hs.rename(columns={"correctness (1-5)": "h_correctness", "fluency (1-5)": "h_fluency", "language (1-5)": "h_language"})
    hs = hs.merge(pd.read_csv(js_path), left_on=["prompt_id", "model"], right_on=["prompt_id", "model"])
    filled = hs.dropna(subset=["h_correctness", "h_fluency", "h_language"])
    if filled.empty:
        print("the sheet has no scores filled in yet")
    else:
        out = []
        for c in ("correctness", "fluency", "language"):
            h, j = filled[f"h_{c}"].astype(float), filled[c].astype(float)
            out.append({"criterion": c, "n": len(filled), "Spearman": round(h.corr(j, method="spearman"), 3),
                        "exact agreement %": round(100 * (h == j).mean(), 1),
                        "within 1 point %": round(100 * ((h - j).abs() <= 1).mean(), 1)})
        df_agree = pd.DataFrame(out).set_index("criterion")
        display(df_agree)
        REPORT.append(("Agreement between the LLM judge and our own ratings", md_table(df_agree, "{:.3f}")))
''')

md("""
## 7. Failure cases

Examples for the qualitative analysis: answers in the wrong language, Urdu answers with
English mixed in (code-switching), answers that never stopped, and the lowest-scored answers
of our model with the judge's comment. Then a few prompts side by side for all models.
""")
code(r'''
gen_dir = os.path.join(RESULTS, "generations")
prompts_path = os.path.join("data", "eval", "eval_prompts.jsonl")
if not (os.path.isdir(gen_dir) and os.path.exists(prompts_path)):
    print("run make_eval_set.py and generate.py first")
else:
    import sys; sys.path.insert(0, ".")
    from chat_format import detect_lang, urdu_share
    P = {p["id"]: p for p in read_jsonl(prompts_path)}
    G = {fn[:-6]: {g["id"]: g for g in read_jsonl(os.path.join(gen_dir, fn)) if g["set"] == "judged"}
         for fn in os.listdir(gen_dir) if fn.endswith(".jsonl")}
    focus = "sft_cpt" if "sft_cpt" in G else sorted(G)[0]
    def show(pid, model, note=""):
        p, g = P[pid], G[model][pid]
        print(f"--- [{model}] {pid}  {note}")
        print("PROMPT:", p["prompt"][:300].replace("\n", " "))
        print("ANSWER:", (g["output"] or "(empty)")[:500].replace("\n", " "))
        if p.get("reference"): print("REFERENCE:", p["reference"][:200].replace("\n", " "))
        print()
    gm = G[focus]
    wrong = [i for i, g in gm.items() if detect_lang(g["output"] or "") != g["expected_lang"]]
    mixed = [i for i, g in gm.items() if g["expected_lang"] == "ur" and g["output"] and 0.2 < (urdu_share(g["output"]) or 0) < 0.8]
    nostop = [i for i, g in gm.items() if not g["stopped"]]
    print(f"{focus}: wrong language {len(wrong)}, code-switching {len(mixed)}, did not stop {len(nostop)} (of {len(gm)})\n")
    for title, ids in (("WRONG LANGUAGE", wrong), ("CODE-SWITCHING", mixed), ("DID NOT STOP", nostop)):
        print(f"===== {title} =====")
        for pid in ids[:3]: show(pid, focus)
    if os.path.exists(js_path):
        low = js[js.model == focus].sort_values("overall").head(5)
        print("===== LOWEST JUDGE SCORES =====")
        for _, r in low.iterrows(): show(r.prompt_id, focus, f"overall {r.overall:.2f}: {r.comment}")
''')
code(r'''
# the same prompts, every model side by side (change the ids to pick other examples)
if os.path.isdir(gen_dir) and os.path.exists(prompts_path):
    pick = [i for i in P if i.endswith("-00")][:4]
    for pid in pick:
        print("=" * 100); print(pid, "|", P[pid]["prompt"][:200].replace("\n", " "))
        for m in [m for m in MODELS if m in G] + sorted(set(G) - set(MODELS)):
            print(f"  [{MODEL_LABEL.get(m, m)}] {(G[m][pid]['output'] or '(empty)')[:300]}".replace("\n", " "))
''')

md("## 8. Write all tables to `results/report_tables.md`")
code(r'''
with open(os.path.join(RESULTS, "report_tables.md"), "w", encoding="utf-8") as f:
    f.write("# Tables for the report\n")
    for title, table in REPORT:
        f.write(f"\n## {title}\n\n{table}\n")
print(f"wrote {len(REPORT)} tables to results/report_tables.md; figures are in {FIG}")
''')

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "analysis.ipynb")
print("wrote analysis.ipynb")
