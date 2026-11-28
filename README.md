# Market Basket Analysis: Apriori and FP-Growth from scratch

**Problem.** Which grocery items are bought together? Association rule mining
answers this by finding frequent itemsets and turning them into rules such as
"customers who buy jam also buy butter".

**Data.** A small hand-built dataset of 20 grocery transactions with 9 items
(`data/transactions.csv`), designed so the whole process can be followed by
hand. The speed comparison uses synthetic data of up to 10,000 transactions.

## What I did
1. Implemented **Apriori** (level-wise search with candidate pruning) in plain Python.
2. Implemented **FP-Growth** (FP-tree construction + recursive mining of conditional
   pattern bases) in plain Python.
3. Generated association rules and computed **support, confidence and lift**.
4. Verified that both algorithms return identical itemsets (an assertion in the
   notebook and in the script, also on the synthetic benchmark data).
5. Compared speed on synthetic data.

## Key findings (min support 0.2, min confidence 0.6)
| Rule | Support | Confidence | Lift |
|---|---|---|---|
| jam → butter | 0.20 | 0.80 | 1.78 |
| eggs → bread | 0.35 | 1.00 | 1.43 |
| butter → bread | 0.40 | 0.89 | 1.27 |
| milk → bread | 0.30 | 0.60 | 0.86 |

- **jam → butter** is the strongest link: 4 of the 5 baskets with jam also contain butter.
- **eggs → bread** has confidence 1.0, but bread is in 70% of all baskets, so the lift is modest.
- **milk → bread** passes the confidence threshold, but its lift is below 1: milk
  buyers are actually *less* likely than average to buy bread. Confidence alone is
  misleading; always check lift.
- Apriori and FP-Growth found the same 10 frequent itemsets. On synthetic data
  FP-Growth was about 3-5x faster, because it scans the data twice and avoids
  generating and testing many candidates (`results/benchmark.csv`).

The FP-tree for this dataset (`results/fp_tree.txt`):
```
{root}
├── bread (14)
│   ├── milk (6)
│   │   ├── butter (3)
│   │   │   └── eggs (1)
│   │   ├── eggs (1)
│   │   └── cereal (1)
│   ├── butter (5)
│   │   ├── eggs (2)
│   │   │   └── jam (1)
│   │   └── jam (2)
│   └── eggs (3)
├── milk (4)
│   ├── jam (1)
│   └── cereal (2)
├── butter (1)
│   └── jam (1)
└── cereal (1)
```

## How to run
**Jupyter Notebook (recommended):** open `market_basket_analysis.ipynb` and choose
**Kernel → Restart & Run All**. It walks through every step with explanations.

**Or from the command line:**
```bash
pip install -r requirements.txt
python market_basket.py                  # full analysis, writes results/
python market_basket.py --min-support 0.15 --min-confidence 0.5
```

## Project structure
```
market_basket_analysis.ipynb step-by-step notebook with explanations
data/transactions.csv        input baskets
market_basket.py             Apriori, FP-Growth, rules, benchmark
results/                     itemsets, rules, FP-tree, plot, benchmark
```

## Limitations
The dataset is tiny and made up, so the rules illustrate the method rather than
real shopping behavior. With so few baskets, a single transaction moves support
by 5 percentage points.
