from pathlib import Path
import pandas as pd
from config import build_loaders, make_model, fit, evaluate, set_seed

MODELS = ("cnn",) #("gru", "lstm", "cnn")  
T = 16                           # window length in weeks
SEEDS = (0, 1, 2)
EVAL_TEST = True                 

df = pd.read_parquet("data/processed/features.parquet")

rows = []
for name in MODELS:
    for seed in SEEDS:
        print(f"\n=== {name} | T={T} | seed {seed} ===")
        set_seed(seed)
        loaders, metas, pos_weight = build_loaders(df, T=T, seed=seed)
        n_features = next(iter(loaders["train"]))[0].shape[2]
        model = make_model(name, n_features)
        best_val = fit(model, loaders, metas, pos_weight)
        row = {"model": name, "seed": seed, "val_PR_AUC_onset": best_val}
        if EVAL_TEST:
            test = evaluate(model, loaders["test"], metas["test"])
            row.update({f"test_{k}": v for k, v in test.items()})
        rows.append(row)

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\n", res.round(3).to_string(index=False))
print("\nMean over seeds:\n", res.drop(columns="seed").groupby("model").mean().round(3).to_string())

Path("models").mkdir(exist_ok=True)
res.to_csv(f"models/deep_learning_models/dl_T{T}_final_test_results.csv", index=False)