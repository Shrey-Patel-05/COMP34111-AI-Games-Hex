"""Plot the 11×11 Hex agent's win rates from the saved experiment reports."""

import argparse
import json
from pathlib import Path


REPORTS = Path(__file__).resolve().parent / "docs"
BRANCHES = {
    "swap": ("Red · swap", "#b04741"),
    "placement": ("Red · placement", "#bd7827"),
    "free_choice": ("Red · opponent chooses", "#7a4d9a"),
    "blue": ("Starting Blue", "#266b9c"),
}


def load_report(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def counts(row):
    return row["wins"], row["games"]


def pooled_counts(results, branch):
    rows = [opponent[branch] for opponent in results.values()]
    return sum(row["wins"] for row in rows), sum(row["games"] for row in rows)


def percent(result):
    wins, games = result
    return 100 * wins / games


def history(first, longer, opening, final):
    stages = []
    for label, report, key in (
        ("Hand-set", first, "initial"),
        ("800 games", first, "trained"),
        ("4,400 games", longer, "trained"),
    ):
        sides = report["extra_evaluation"][key]["heuristic"]
        stages.append((label, counts(sides["RED"]), counts(sides["BLUE"])))
    stages.append(("Opening", counts(opening["final"]["11"]["starting_red"]["free_choice"]),
                   counts(opening["final"]["11"]["starting_blue"]["selected_weights"])))
    sides = final["test"]["selected"]["heuristic"]
    stages.append(("Fine-tuned", counts(sides["free_choice"]), counts(sides["blue"])))
    return stages


def print_table(stages, runs, final):
    def display(result):
        wins, games = result
        return f"{wins}/{games} ({percent(result):.1f}%)"

    print("11×11 history vs. fixed heuristic (free swap choice; seed sets vary)")
    for label, red, blue in stages:
        print(f"  {label:15} Red {display(red):16} Blue {display(blue)}")
    for title, report in runs:
        print(f"\n{title} validation (two opponents)")
        for snapshot in report["snapshots"]:
            results = snapshot["validation"]
            print(f"  {snapshot['games']:3} games  " + "  ".join(
                f"{branch}: {display(pooled_counts(results, branch))}"
                for branch in ("swap", "placement", "blue")
            ))
    print("\nHeld-out test (three opponents; same seeds for both checkpoints)")
    for branch, (label, _) in BRANCHES.items():
        before = pooled_counts(final["test"]["baseline"], branch)
        after = pooled_counts(final["test"]["selected"], branch)
        print(f"  {label:24} {display(before):16} → {display(after)}")


def plot(stages, runs, final, output, show, plt, percent_formatter):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle("Hex win-rate evolution · 11×11", fontsize=17, fontweight="bold")
    for ax in axes.flat:
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 25))
        ax.yaxis.set_major_formatter(percent_formatter(100))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 0]
    labels, red, blue = zip(*stages)
    x = range(len(labels))
    for values, label, color, marker, linestyle in (
        (red, "Starting Red", BRANCHES["swap"][1], "o", "-"),
        (blue, "Starting Blue", BRANCHES["blue"][1], "s", "--"),
    ):
        ax.plot(x, [percent(row) for row in values], marker=marker,
                linestyle=linestyle, color=color, label=label)
    ax.set_xticks(x, labels)
    ax.set_title("Model versions vs. the fixed heuristic\nFree swap choice · seed sets and sample sizes vary")
    ax.legend(loc="center left")

    for ax, (title, report) in zip((axes[0, 1], axes[1, 0]), runs):
        snapshots = report["snapshots"]
        game_counts = [snapshot["games"] for snapshot in snapshots]
        for branch, marker, linestyle in (("blue", "s", "--"), ("placement", "o", "-"), ("swap", "D", ":")):
            label, color = BRANCHES[branch]
            rates = [percent(pooled_counts(snapshot["validation"], branch)) for snapshot in snapshots]
            ax.plot(game_counts, rates, marker=marker, linestyle=linestyle, color=color, label=label)
        ax.axvline(report["selected_after_games"], color="#666666", alpha=0.45, linewidth=1)
        ax.set_xticks(game_counts)
        ax.set_xlabel("Fine-tuning games")
        ax.set_title(f"{title} validation\n6 games per branch and checkpoint")
        ax.legend(loc="center left")

    ax = axes[1, 1]
    x = range(len(BRANCHES))
    for key, label, color, offset in (
        ("baseline", "Opening checkpoint", "#777777", -0.19),
        ("selected", "Fine-tuned", "#28756c", 0.19),
    ):
        results = [pooled_counts(final["test"][key], branch) for branch in BRANCHES]
        bars = ax.bar([i + offset for i in x], [percent(row) for row in results],
                      width=0.36, color=color, label=label)
        ax.bar_label(bars, labels=[f"{wins}/{games}" for wins, games in results], fontsize=9, padding=2)
    ax.set_xticks(x, ["Red\nswap", "Red\nplacement", "Red\nfree choice", "Blue"])
    ax.set_title("Held-out test · three heuristic opponents")
    ax.legend(loc="lower center")
    fig.savefig(output, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("winrate-evolution.png"))
    parser.add_argument("--show", action="store_true", help="Also open the plot in a window")
    parser.add_argument("--table", action="store_true", help="Print the numbers without plotting")
    args = parser.parse_args()

    first, longer, opening, final, swap = (
        load_report(name) for name in (
            "q-learning-stats.json", "q-learning-heuristic-heavy-stats.json",
            "q-learning-opening-stats.json", "q-learning-continuation-stats.json",
            "q-learning-continuation-swap-stats.json",
        )
    )
    stages = history(first, longer, opening, final)
    runs = (("Placement-heavy", final), ("Swap-heavy", swap))
    if args.table:
        print_table(stages, runs, final)
        return
    try:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.exit(1, "Install matplotlib with python -m pip install matplotlib, or run with --table.\n")
    plot(stages, runs, final, args.output, args.show, plt, PercentFormatter)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
