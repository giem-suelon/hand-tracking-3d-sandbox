"""Write reports/gestures.md and reports/confusion.png (model vs rule baseline).

Usage: python tools/evaluate_gestures.py [--data data/gestures] [--out reports]
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tools.train_gestures import evaluate_split  # noqa: E402


def _table(title: str, block: dict, labels: list[str]) -> str:
    rows = [f"### {title}", "", f"Accuracy: **{block['accuracy']:.3f}**; "
            f"mean single-sample predict latency: **{block['latency_ms']:.3f} ms**", "",
            "| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for lab in labels:
        r = block["report"][lab]
        rows.append(f"| {lab} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")
    return "\n".join(rows) + "\n"


def evaluate(data_dir: str, out_dir: str, seed: int = 0) -> dict:
    res = evaluate_split(data_dir, seed)
    labels = res["labels"]
    os.makedirs(out_dir, exist_ok=True)
    md = ["# Gesture classifier evaluation", ""]
    if "loso" in res:
        lo = res["loso"]

        def per(block: dict) -> str:
            return ", ".join(f"{sid} {acc:.3f}" for sid, acc in block["per_session"].items())

        md += [f"**Headline: leave-one-session-out accuracy over {lo['n_sessions']} sessions** - "
               f"MLP (live model) {lo['model']['mean']:.3f} +/- {lo['model']['std']:.3f}; "
               f"RF-200 {lo['rf']['mean']:.3f} +/- {lo['rf']['std']:.3f}; "
               f"rule baseline {res['rules_all']['accuracy']:.3f} over all {res['n_sessions']} sessions "
               f"({res['rules_all']['n']} samples; the rules are not trained, so every session is test data).", "",
               f"Per held-out session: MLP: {per(lo['model'])}. RF-200: {per(lo['rf'])}.", ""]
    else:
        md += [f"Rule baseline over all {res['n_sessions']} sessions: {res['rules_all']['accuracy']:.3f} "
               f"({res['rules_all']['n']} samples).", ""]
    md += ["The MLP's early-stopping validation split (10% of its training data) is random and "
           "not grouped by session; it only affects when training stops, never the reported test scores.", ""]
    md += [f"The tables below come from the held-out session(s) {', '.join(res['test_sessions'])} "
           f"({res['n_test']} test samples, {res['n_train']} train). The deployed model "
           "(`models/gestures.joblib`, MLP) is refit on all sessions, so it is not the model measured here. "
           "Latency covers feature extraction plus inference for one sample.", "",
           _table("MLP (live model)", res["model"], labels),
           _table("Random forest, 200 trees (comparison)", res["rf"], labels),
           _table("Rule baseline", res["rules"], labels)]
    with open(os.path.join(out_dir, "gestures.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    fig, ax = plt.subplots(figsize=(5, 4.2))
    cm = res["model"]["confusion"]
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"MLP confusion ({res['model']['accuracy']:.2f})")
    for i, row in enumerate(cm):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion.png"), dpi=120)
    plt.close(fig)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "gestures"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = evaluate(a.data, a.out, a.seed)
    print(f"MLP {res['model']['accuracy']:.3f}, RF {res['rf']['accuracy']:.3f}, rules {res['rules']['accuracy']:.3f}; wrote {a.out}")


if __name__ == "__main__":
    main()
