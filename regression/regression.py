"""Used car prices: should the dealer buy this car?

Fits a multiple linear regression of lot sale price on car features,
compares it to an average-price baseline on held-out test cars, and
applies the dealer's buy/pass rule to 40 auction lots.

Run:  python regression.py   (writes results to output/)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

SEED = 42
PREP_COST = 1_500  # inspection, reconditioning, detailing, lot time

ALL_FEATURES = ["Mileage_K", "Age_Years", "Horsepower", "Accident_yes", "Num_Owners"]


def prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Accident_yes"] = (df["Accident"] == "yes").astype(int)
    return df


def fit_ols(train: pd.DataFrame, features: list[str]):
    X = sm.add_constant(train[features])
    return sm.OLS(train["Sale_Price"], X).fit()


def predict(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict(sm.add_constant(df[features], has_constant="add")).to_numpy()


def r2(y, yhat) -> float:
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2)


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def main():
    cars = prep(pd.read_csv(HERE / "data" / "used_car_sales.csv"))
    lots = prep(pd.read_csv(HERE / "data" / "auction_lots.csv"))

    # 1. Split 70/30
    train, test = train_test_split(cars, test_size=0.30, random_state=SEED)
    print(f"Data: {len(cars)} cars -> train {len(train)}, test {len(test)}")

    # 2. Fit: all features, then drop any feature that does not earn its place
    full = fit_ols(train, ALL_FEATURES)
    print("\n=== Full model (all five features) ===")
    print(full.summary())

    weak = [f for f in ALL_FEATURES if full.pvalues[f] > 0.05]
    v1_features = [f for f in ALL_FEATURES if f not in weak]
    reduced = fit_ols(train, v1_features) if weak else full
    if weak:
        print(f"\n=== Reduced model (dropped {weak}) ===")
        print(reduced.summary())
    print(f"\nAdjusted R2: full {full.rsquared_adj:.4f} | reduced {reduced.rsquared_adj:.4f}")

    # Hand over the reduced model unless dropping features costs adjusted R2
    if weak and reduced.rsquared_adj >= full.rsquared_adj - 0.001:
        v1, feats, dropped = reduced, v1_features, weak
    else:
        v1, feats, dropped = full, ALL_FEATURES, []
    print(f"v1 features: {feats}; dropped: {dropped}")

    # 3. Evaluate on test cars: baseline (training mean) vs v1
    baseline_price = train["Sale_Price"].mean()
    y = test["Sale_Price"].to_numpy()
    base_pred = np.full_like(y, baseline_price, dtype=float)
    v1_pred = predict(v1, test, feats)
    fit = pd.DataFrame(
        {
            "model": ["baseline (training average)", "v1 regression"],
            "test_R2": [r2(y, base_pred), r2(y, v1_pred)],
            "test_RMSE_dollars": [rmse(y, base_pred), rmse(y, v1_pred)],
        }
    )
    print(f"\nBaseline predicted price (training average): ${baseline_price:,.0f}")
    print(fit.round(3).to_string(index=False))

    # 4. Decision rule
    def v1_rule(car: dict, auction_price: float) -> str:
        """Buy if auction price + prep cost is below v1's predicted lot price."""
        row = pd.DataFrame([car])
        if "Accident_yes" not in row:
            row["Accident_yes"] = (row["Accident"] == "yes").astype(int)
        predicted = predict(v1, row, feats)[0]
        return "buy" if auction_price + PREP_COST < predicted else "pass"

    def baseline_rule(car: dict, auction_price: float) -> str:
        return "buy" if auction_price + PREP_COST < baseline_price else "pass"

    lots["v1_predicted"] = predict(v1, lots, feats)
    lots["profit_if_bought"] = lots["Later_Sale_Price"] - lots["Auction_Price"] - PREP_COST
    records = lots.to_dict("records")
    lots["v1_decision"] = [v1_rule(r, r["Auction_Price"]) for r in records]
    lots["baseline_decision"] = [baseline_rule(r, r["Auction_Price"]) for r in records]

    rows = []
    for name, col in [("baseline", "baseline_decision"), ("v1", "v1_decision")]:
        bought = lots[lots[col] == "buy"]
        rows.append(
            {
                "rule": name,
                "cars_bought": len(bought),
                "money_losing_bought": int((bought["profit_if_bought"] < 0).sum()),
                "total_profit": int(bought["profit_if_bought"].sum()),
                "profit_per_car_bought": round(bought["profit_if_bought"].mean(), 0) if len(bought) else 0,
            }
        )
    decision = pd.DataFrame(rows)
    print("\n=== Decision on 40 auction lots ===")
    print(decision.to_string(index=False))

    # Save outputs
    coef = pd.DataFrame({"coef": v1.params, "p_value": v1.pvalues, "ci_low": v1.conf_int()[0], "ci_high": v1.conf_int()[1]})
    coef.round(4).to_csv(OUT / "v1_coefficients.csv")
    (OUT / "v1_summary.txt").write_text(str(v1.summary()))
    (OUT / "full_model_summary.txt").write_text(str(full.summary()))
    fit.round(4).to_csv(OUT / "test_fit.csv", index=False)
    decision.to_csv(OUT / "auction_decisions_summary.csv", index=False)
    lots[["Lot", "Auction_Price", "v1_predicted", "Later_Sale_Price", "profit_if_bought",
          "baseline_decision", "v1_decision"]].round(0).to_csv(OUT / "auction_decisions_by_lot.csv", index=False)

    # Chart: predicted vs actual on test cars
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y, v1_pred, s=22, color="#1f4e79", label=f"v1 regression (RMSE ${rmse(y, v1_pred):,.0f})")
    ax.scatter(y, base_pred, s=22, color="#bbbbbb", marker="_", label=f"Baseline: average price (RMSE ${rmse(y, base_pred):,.0f})")
    lo, hi = 0, max(y.max(), v1_pred.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], ls="--", color="black", lw=1, label="Perfect prediction")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual sale price ($)"); ax.set_ylabel("Predicted sale price ($)")
    ax.set_title(f"Test cars (n={len(test)}): predicted vs actual")
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "predicted_vs_actual.png", dpi=200)
    print(f"\nSaved outputs to {OUT.relative_to(HERE.parent)}/")


if __name__ == "__main__":
    main()
