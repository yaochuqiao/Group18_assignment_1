# src/analysis/analysis_q1d.py
"""
Investment analysis: evaluate lifetime profitability of battery investments
under linear scaling assumptions (Question 1(d): iii and iv).

Produces:
 - CSV summary of results for every (scenario, k)
 - Plots: annual net benefit vs k; payback years vs k
 - A small table with the best k for each scenario
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))  # add src to path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from data_ops.data_loader import DataLoader
from opt_model.opt_model_c import OptModelBattery

OUTPUT_DIR = Path("src/output/question2d")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Load base data/params
# ----------------------------
loader = DataLoader(Path("data"))
# Q2(d) uses same data as Q1(b)/Q1(c)
loader.load_question1b()
base_params = loader.get_params_for_q1b()

T = int(base_params["T"])

# Base battery reference (these should match your OptModelBattery defaults)
S0 = 5.0         # reference energy capacity (kWh) used in opt_model_c defaults
P0 = 2.0         # reference charge/discharge power (kW)
s0_frac = 0.5    # initial SoC as fraction of capacity (keep same relation)

# ----------------------------
# Experiment setup (scenarios)
# ----------------------------
# Consumer flexibility scenarios (use same alpha values as before)
alpha_list = [0.01, 1.0, 100.0]

# Capex per kWh scenarios (DKK per kWh). Choose representative values.
# You may change these to market-appropriate numbers.
capex_list = [200.0, 400.0, 800.0]  # DKK / kWh

# Battery scale grid (k): multiply reference battery by k
k_grid = np.linspace(0.0, 3.0, 13)  # 0.0, 0.25, ..., 3.0

# Lifetime / economics assumptions
life_years = 10
days_per_year = 365

# Storage for results
rows = []

# ----------------------------
# Main grid search
# ----------------------------
print("Starting investment grid search...")
for alpha in alpha_list:
    for capex in capex_list:
        print(f"\nScenario: alpha={alpha}, capex={capex} DKK/kWh")
        for k in tqdm(k_grid, desc=f"  k loop (alpha={alpha}, capex={capex})", leave=False):
            # create battery parameters scaled by k
            S_max = k * S0
            P_ch_max = k * P0
            P_dis_max = k * P0
            s0 = s0_frac * S_max

            # If k == 0, keep s0 at 0 (no battery)
            if k == 0:
                s0 = 0.0

            battery_params = {
                "S_max": S_max,
                "S_min": 0.0,
                "P_ch_max": P_ch_max,
                "P_dis_max": P_dis_max,
                "eta_ch": 0.95,
                "eta_dis": 0.95,
                "s0": s0,
                "c_bat": 0.0,
            }

            # Operational params: copy base params but make sure arrays are numpy arrays
            params = {
                "T": base_params["T"],
                "pv_max": np.array(base_params["pv_max"]),
                "p": np.array(base_params["p"]),
                "g": np.array(base_params["g"]),
                "c_pv": np.array(base_params["c_pv"])
            }

            # Choose an Lref for the scenario -- here we use a uniform reference for simplicity.
            Lref = np.full(int(params["T"]), 8.0 / int(params["T"]))

            # Build model and solve daily op problem
            model = OptModelBattery(params, Lref=Lref, alpha=alpha, battery_params=battery_params)
            try:
                res = model.solve(verbose=False)
            except Exception as e:
                # If solver fails, record NaNs and continue
                print(f"  Solver failed for k={k:.2f}: {e}")
                rows.append({
                    "alpha": alpha,
                    "capex": capex,
                    "k": k,
                    "daily_obj": np.nan,
                    "daily_profit": np.nan,
                    "annual_profit": np.nan,
                    "capex_total": capex * k * S0,
                    "annualized_capex": (capex * k * S0) / life_years,
                    "annual_net": np.nan,
                    "payback_years": np.nan
                })
                continue

            # daily objective (model minimized cost+discomfort) -> daily profit = -obj
            daily_obj = float(res["obj"])
            daily_profit = -daily_obj  # positive = profit

            annual_profit = daily_profit * days_per_year
            capex_total = capex * k * S0  # cost to buy/install
            annualized_capex = capex_total / life_years
            annual_net = annual_profit - annualized_capex

            # payback (years) defined as capex_total / annual_profit if profit>0, else inf
            if daily_profit > 1e-8:
                payback = capex_total / (daily_profit * days_per_year)
            else:
                payback = np.nan

            rows.append({
                "alpha": alpha,
                "capex": capex,
                "k": k,
                "daily_obj": daily_obj,
                "daily_profit": daily_profit,
                "annual_profit": annual_profit,
                "capex_total": capex_total,
                "annualized_capex": annualized_capex,
                "annual_net": annual_net,
                "payback_years": payback
            })

# ----------------------------
# Save CSV with full results
# ----------------------------
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_DIR / "investment_grid_results_q2d.csv", index=False)
print("Saved detailed results to", OUTPUT_DIR / "investment_grid_results_q2d.csv")

# ----------------------------
# Summaries and plots
# ----------------------------
# For each (alpha, capex) plot annual_net vs k and payback vs k
for alpha in alpha_list:
    plt.figure(figsize=(8,4))
    for capex in capex_list:
        sub = df[(df["alpha"]==alpha) & (df["capex"]==capex)]
        plt.plot(sub["k"], sub["annual_net"], marker='o', label=f"capex={capex} DKK/kWh")
    plt.axhline(0, color='k', linewidth=0.6, linestyle='--')
    plt.title(f"Annual net benefit vs battery size k (alpha={alpha})")
    plt.xlabel("Battery scale factor k (times reference)")
    plt.ylabel("Annual net benefit (DKK/year)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"annual_net_vs_k_alpha_{alpha}.png")
    plt.close()

    plt.figure(figsize=(8,4))
    for capex in capex_list:
        sub = df[(df["alpha"]==alpha) & (df["capex"]==capex)]
        plt.plot(sub["k"], sub["payback_years"], marker='o', label=f"capex={capex} DKK/kWh")
    plt.title(f"Simple payback (years) vs battery size k (alpha={alpha})")
    plt.xlabel("Battery scale factor k")
    plt.ylabel("Payback (years); NaN means no positive cashflow")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"payback_vs_k_alpha_{alpha}.png")
    plt.close()

# Find the best k (max annual_net) for each (alpha, capex)
best_rows = []
for alpha in alpha_list:
    for capex in capex_list:
        sub = df[(df["alpha"]==alpha) & (df["capex"]==capex)]
        if sub.empty:
            continue
        idx = sub["annual_net"].idxmax()
        best = sub.loc[idx]
        best_rows.append(best.to_dict())

best_df = pd.DataFrame(best_rows)
best_df.to_csv(OUTPUT_DIR / "best_size_per_scenario_q2d.csv", index=False)
print("Saved best-size summary to", OUTPUT_DIR / "best_size_per_scenario_q2d.csv")

print("Plots and summaries saved to", OUTPUT_DIR)
