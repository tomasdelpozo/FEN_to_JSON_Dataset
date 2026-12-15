"""Codex-assisted figures and LaTeX tables from verified result data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

DELIVERY = Path(__file__).resolve().parents[1]
OUT = DELIVERY / "thesis_latex/src/figures"
NAVY = "#183c59"
TEAL = "#107972"
MUTED = "#afbec8"


def save(fig, name):
    fig.savefig(OUT / f"research-{name}.pdf", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def table(name, columns, headings, data):
    text = [r"\begin{tabular}{@{}" + columns + "@{}}", r"\toprule",
            " & ".join(headings) + r" \\", r"\midrule"]
    text.extend(" & ".join(map(str, row)) + r" \\" for row in data)
    text.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / f"research-{name}-table.tex").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statistics", required=True, type=Path)
    args = parser.parse_args()
    stats = json.loads(args.statistics.read_bytes())["overall"]
    with (DELIVERY / "verified_results/consolidated_results.csv").open(encoding="utf-8") as file:
        data = {(x["study"], x["group"], x["metric"]): x for x in csv.DictReader(file)}

    def number(study, group, metric):
        return float(data[study, group, metric]["value"])

    def count(study, group, metric):
        return int(number(study, group, metric))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.labelcolor": NAVY, "text.color": NAVY})
    distribution = stats["piece_count_distribution"]
    fig, ax = plt.subplots(figsize=(6.3, 3.15))
    pieces = range(2, 33)
    ax.bar(pieces, [distribution[str(n)] for n in pieces], color=TEAL)
    ax.set(xlabel="Occupied squares", ylabel="Positions", xticks=[2, 8, 12, 16, 20, 24, 28, 32])
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.grid(axis="y", alpha=.13)
    save(fig, "dataset")

    screen = [name for study, name, metric in data if study == "screening_15" and metric == "completed"]
    completed = [count("screening_15", x, "completed") for x in screen]
    strict = [count("screening_15", x, "strict_json") for x in screen]
    schema = [count("screening_15", x, "schema_correct") for x in screen]
    exact = [count("screening_15", x, "fully_correct") for x in screen]
    names = [name.replace("Distill Qwen", "Distill Qwen") for name in screen]
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    ax.barh([i + .19 for i in range(len(screen))], strict, .35, label="Strict JSON", color=MUTED)
    ax.barh([i - .19 for i in range(len(screen))], exact, .35, label="Strict exact", color=TEAL)
    ax.set_yticks(range(len(screen)), [f"{name} ({n})" for name, n in zip(names, completed)])
    ax.invert_yaxis()
    ax.set(xlim=(0, 3.65), xticks=[0, 1, 2, 3], xlabel="Completed responses meeting criterion")
    ax.grid(axis="x", alpha=.13)
    ax.legend(loc="lower right", frameon=False, bbox_to_anchor=(1,.99))
    save(fig, "screen")
    table("screen", "lrrrr", ("Configuration", "Completed", "Strict JSON", "Schema", "Exact"),
          [(n, f"{c}/3", a if c else "--", s if c else "--", e if c else "--")
           for n, c, a, s, e in zip(names, completed, strict, schema, exact)])

    fields = ("board", "turn", "castling", "en_passant", "halfmove_clock", "fullmove_number")
    values = [count("nemotron_fields", x, "field_correct") for x in fields]
    fig, ax = plt.subplots(figsize=(6.15, 2.7))
    ax.barh(range(len(fields)), values, color=[NAVY] + [TEAL] * 5, height=.56)
    ax.set_yticks(range(len(fields)), ("Board", "Side to move", "Castling", "En passant", "Halfmove clock", "Fullmove number"))
    ax.invert_yaxis()
    ax.set(xlim=(0, 208), xticks=[0, 50, 100, 150, 183], xlabel="Correct responses (out of 183)")
    for i, count_ in enumerate(values):
        ax.text(count_ + 3, i, str(count_), va="center")
    ax.grid(axis="x", alpha=.13)
    save(fig, "nemotron")

    groups = ("sin_rag", "fijos_5", "pilot_rag_5", "pilot_rag_10", "pilot_rag_15",
              "pilot_rag_20", "pilot_rag_25", "qwen3b_sin", "nemotron_sin")
    labels = ("No examples", "Fixed 5", "Retrieved 5", "Retrieved 10", "Retrieved 15",
              "Retrieved 20", "Retrieved 25", "Qwen 3B zero-shot", "Nemotron zero-shot")
    fig, ax = plt.subplots(figsize=(6.3, 2.95))
    schema = [count("rag_pilot_5", g, "relaxed_schema") for g in groups[:7]]
    exact = [count("rag_pilot_5", g, "strict_exact") for g in groups[:7]]
    ax.barh(list(range(7)), schema, color=TEAL, height=.5, label="Schema after fence extraction")
    ax.scatter(exact, list(range(7)), marker="D", s=29, zorder=5, color=NAVY, label="Strict exact")
    ax.set_yticks(range(7), labels[:7])
    ax.invert_yaxis()
    ax.set(xlim=(-.2, 5.3), xlabel="Responses meeting criterion (out of 5)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="x", alpha=.13)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), frameon=False, ncol=2, fontsize=9)
    save(fig, "rag")
    table("rag", "lrrrr", ("Condition", "Strict JSON", "Relaxed schema", "Strict exact", "Median (s)"), [
        (label, *[count("rag_pilot_5", group, metric) for metric in
                  ("strict_json", "relaxed_schema", "strict_exact")],
         f"{number('rag_pilot_5', group, 'median_seconds'):.2f}")
        for group, label in zip(groups, labels)
    ])


if __name__ == "__main__":
    main()

