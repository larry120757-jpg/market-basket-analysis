"""Association rule mining from scratch: Apriori and FP-Growth.

Both algorithms find *frequent itemsets* (sets of items that appear together
in at least `min_support` of all transactions). Association rules are then
derived from those itemsets.

Usage:
    python market_basket.py                      # defaults: support 0.2, confidence 0.6
    python market_basket.py --min-support 0.15 --min-confidence 0.5
"""
import argparse
import math
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import pandas as pd

RESULTS = Path("results")


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def load_transactions(path="data/transactions.csv"):
    """Read the CSV and return a list of transactions (each a frozenset of items)."""
    df = pd.read_csv(path)
    return [frozenset(i.strip() for i in row.split(",")) for row in df["items"]]


def min_count_from_support(min_support, n_transactions):
    """Smallest number of transactions that satisfies the support threshold."""
    return math.ceil(min_support * n_transactions - 1e-9)


# --------------------------------------------------------------------------
# 2. Apriori: build itemsets level by level
# --------------------------------------------------------------------------
def apriori(transactions, min_support):
    """Return {itemset: support_count} for all frequent itemsets."""
    min_count = min_count_from_support(min_support, len(transactions))

    # Level 1: single items
    counts = Counter(item for t in transactions for item in t)
    current = {frozenset([i]): c for i, c in counts.items() if c >= min_count}
    frequent = dict(current)

    k = 2
    while current:
        # Join step: combine frequent (k-1)-itemsets into candidates of size k
        prev = list(current)
        candidates = set()
        for a, b in combinations(prev, 2):
            union = a | b
            if len(union) == k:
                # Prune step: every (k-1)-subset must itself be frequent
                if all(frozenset(s) in current for s in combinations(union, k - 1)):
                    candidates.add(union)

        # Count candidates with one pass over the data
        cand_counts = Counter()
        for t in transactions:
            for c in candidates:
                if c <= t:
                    cand_counts[c] += 1

        current = {c: n for c, n in cand_counts.items() if n >= min_count}
        frequent.update(current)
        k += 1
    return frequent


# --------------------------------------------------------------------------
# 3. FP-Growth: compress the data into a tree, then mine the tree
# --------------------------------------------------------------------------
class FPNode:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children = {}


def build_fp_tree(weighted_transactions, min_count):
    """Build an FP-tree.

    weighted_transactions: list of (items, count) pairs.
    Returns (root, header, rank) where header maps item -> list of its tree nodes
    and rank gives each item's position in the global ordering.
    """
    totals = Counter()
    for items, cnt in weighted_transactions:
        for i in items:
            totals[i] += cnt
    frequent = {i: c for i, c in totals.items() if c >= min_count}
    # Most frequent first; ties broken alphabetically so the tree is deterministic
    order = sorted(frequent, key=lambda i: (-frequent[i], i))
    rank = {item: r for r, item in enumerate(order)}

    root = FPNode(None, None)
    header = {}
    for items, cnt in weighted_transactions:
        path = sorted((i for i in items if i in rank), key=rank.get)
        node = root
        for item in path:
            child = node.children.get(item)
            if child is None:
                child = FPNode(item, node)
                node.children[item] = child
                header.setdefault(item, []).append(child)
            child.count += cnt
            node = child
    return root, header, rank


def mine_fp_tree(header, min_count, suffix, frequent):
    """Recursively mine frequent itemsets from an FP-tree."""
    for item, nodes in header.items():
        support = sum(n.count for n in nodes)
        itemset = suffix | {item}
        frequent[frozenset(itemset)] = support

        # Conditional pattern base: the prefix path above every node of `item`
        base = []
        for node in nodes:
            path, p = [], node.parent
            while p is not None and p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                base.append((path, node.count))

        _, cond_header, _ = build_fp_tree(base, min_count)
        if cond_header:
            mine_fp_tree(cond_header, min_count, itemset, frequent)


def fp_growth(transactions, min_support):
    """Return ({itemset: support_count}, root_of_global_tree, rank)."""
    min_count = min_count_from_support(min_support, len(transactions))
    weighted = [(t, 1) for t in transactions]
    root, header, rank = build_fp_tree(weighted, min_count)
    frequent = {}
    mine_fp_tree(header, min_count, frozenset(), frequent)
    return frequent, root, rank


def tree_to_text(root, rank):
    """Pretty-print the FP-tree, e.g.  bread (14)."""
    lines = ["{root}"]

    def walk(node, prefix):
        kids = sorted(node.children.values(), key=lambda n: rank[n.item])
        for i, kid in enumerate(kids):
            last = i == len(kids) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{kid.item} ({kid.count})")
            walk(kid, prefix + ("    " if last else "│   "))

    walk(root, "")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 4. Association rules
# --------------------------------------------------------------------------
def association_rules(frequent, n_transactions, min_confidence):
    """Generate rules A -> B from frequent itemsets.

    support    = P(A and B)
    confidence = P(B | A)       = support(A and B) / support(A)
    lift       = confidence / P(B); > 1 means A and B co-occur more than by chance
    """
    rows = []
    for itemset, count in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent in map(frozenset, combinations(itemset, r)):
                consequent = itemset - antecedent
                conf = count / frequent[antecedent]
                if conf >= min_confidence:
                    lift = conf / (frequent[consequent] / n_transactions)
                    rows.append({
                        "antecedent": ", ".join(sorted(antecedent)),
                        "consequent": ", ".join(sorted(consequent)),
                        "support": count / n_transactions,
                        "confidence": conf,
                        "lift": lift,
                    })
    cols = ["antecedent", "consequent", "support", "confidence", "lift"]
    return (pd.DataFrame(rows, columns=cols)
            .sort_values(["lift", "confidence"], ascending=False)
            .reset_index(drop=True))


def itemsets_to_df(frequent, n):
    return (pd.DataFrame(
        [{"itemset": ", ".join(sorted(s)), "size": len(s), "count": c, "support": c / n}
         for s, c in frequent.items()])
        .sort_values(["size", "count", "itemset"], ascending=[True, False, True])
        .reset_index(drop=True))


# --------------------------------------------------------------------------
# 5. Speed comparison on synthetic data (the toy dataset is too small to show it)
# --------------------------------------------------------------------------
def synthetic_transactions(n, n_items=30, basket=6, seed=0):
    import random
    rng = random.Random(seed)
    # a few popular items so that frequent itemsets exist
    weights = [1 / (i + 1) ** 0.7 for i in range(n_items)]
    items = [f"item{i}" for i in range(n_items)]
    return [frozenset(rng.choices(items, weights, k=basket)) for _ in range(n)]


def benchmark(sizes=(1000, 5000, 10000), min_support=0.05):
    rows = []
    for n in sizes:
        data = synthetic_transactions(n)
        t0 = time.perf_counter()
        a = apriori(data, min_support)
        t_a = time.perf_counter() - t0
        t0 = time.perf_counter()
        f, _, _ = fp_growth(data, min_support)
        t_f = time.perf_counter() - t0
        assert a == f, "Apriori and FP-Growth disagree!"
        rows.append({"transactions": n, "itemsets_found": len(a),
                     "apriori_s": round(t_a, 3), "fpgrowth_s": round(t_f, 3),
                     "speedup": round(t_a / t_f, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-support", type=float, default=0.2)
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--no-benchmark", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)

    # Imported here (not at the top) so importing this module inside a Jupyter
    # notebook does not change the notebook's plotting backend.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    transactions = load_transactions()
    n = len(transactions)
    print(f"{n} transactions, min_support={args.min_support}, "
          f"min_confidence={args.min_confidence}\n")

    frequent_a = apriori(transactions, args.min_support)
    frequent_f, root, rank = fp_growth(transactions, args.min_support)
    assert frequent_a == frequent_f, "Apriori and FP-Growth disagree!"
    print(f"Both algorithms found the same {len(frequent_a)} frequent itemsets.\n")

    itemsets = itemsets_to_df(frequent_a, n)
    print(itemsets.to_string(index=False))
    itemsets.to_csv(RESULTS / "frequent_itemsets.csv", index=False)

    rules = association_rules(frequent_a, n, args.min_confidence)
    print(f"\n{len(rules)} rules (sorted by lift):")
    print(rules.round(3).to_string(index=False))
    rules.to_csv(RESULTS / "rules.csv", index=False)

    tree_text = tree_to_text(root, rank)
    (RESULTS / "fp_tree.txt").write_text(tree_text, encoding="utf-8")
    print("\nFP-tree:\n" + tree_text)

    # Plot: support vs confidence, colour = lift
    if len(rules):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        sc = ax.scatter(rules["support"], rules["confidence"], c=rules["lift"],
                        cmap="viridis", s=70, edgecolor="black")
        fig.colorbar(sc, label="lift")
        ax.set_xlabel("support")
        ax.set_ylabel("confidence")
        ax.set_title("Association rules")
        fig.tight_layout()
        fig.savefig(RESULTS / "rules_plot.png", dpi=130)

    if not args.no_benchmark:
        print("\nSpeed comparison on synthetic data (min_support=0.05):")
        bench = benchmark()
        print(bench.to_string(index=False))
        bench.to_csv(RESULTS / "benchmark.csv", index=False)


if __name__ == "__main__":
    main()
