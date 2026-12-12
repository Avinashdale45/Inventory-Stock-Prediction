"""Train + evaluate models and save model.joblib (run: python train.py)."""
import os, json, joblib
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from stock_utils import find_data, load_data, run_comparison, fit_final, TARGET

if __name__ == "__main__":
    df = load_data(find_data("."))
    print("rows:", len(df)); print(df[TARGET].value_counts())
    r = run_comparison(df)
    print(r["results"]); print("best:", r["best"]); print(r["report"])
    print(r["importance"].head(8))
    joblib.dump(fit_final(df, r["best"]), "model.joblib")
    json.dump({"best": r["best"], "results": r["results"].to_dict("index")}, open("metrics.json", "w"), indent=2)
    print("saved model.joblib")
