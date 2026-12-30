"""
reproduce.py - regenerates the results reported in the preprint.

Usage:
    python reproduce.py            # full run (about 10-15 minutes)
    python reproduce.py --quick    # smoke test (about 1 minute, results not meaningful)
    python reproduce.py --sensitivity   # also re-run Table 1 with an alternative CVaR value

Requires data/usd_irr_daily.csv (see data/README.md).
Outputs are written to results/.
"""
import argparse, json, time
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.agents import FirmAgent, ACTION_PROFILES, N_ACTIONS
from src.evt_utils import fit_gpd, cvar_from_gpd

N_AGENTS, EPISODE_LENGTH, BANKRUPTCY = 10, 250, 0.25
LAMBDA1, LAMBDA2, L1_START = 0.4, 0.3, 0.03
LIQ_DRAG, CONTAGION, IMBAL_FRAC = 0.004, 0.03, 0.3
ACTION_NAMES = [ACTION_PROFILES[a]["name"] for a in range(N_ACTIONS)]


def train(seed, risk_aware, n_episodes, shocks, std, cvar_shock,
          annealed=False, interaction=False, imbalanced=False):
    rng = np.random.default_rng(seed)
    agents = [FirmAgent(i, rng) for i in range(N_AGENTS)]
    decay = int(0.6 * n_episodes * EPISODE_LENGTH)
    step = 0
    chosen = {a: [0, 0] for a in range(N_ACTIONS)}   # [bankruptcies, times chosen]
    bankruptcies = contagion = 0
    for ep in range(n_episodes):
        for ag in agents:
            ag.cash_ratio, ag.alive = 1.0, True
        if imbalanced and rng.random() < IMBAL_FRAC:
            agents[int(rng.integers(0, N_AGENTS))].cash_ratio = 0.35
        if risk_aware:
            lam1 = (L1_START + min(ep / (0.7 * n_episodes), 1.0) * (LAMBDA1 - L1_START)) if annealed else LAMBDA1
        else:
            lam1 = 0.0
        last = 0.0
        for _ in range(EPISODE_LENGTH):
            shock = rng.choice(shocks)
            sb = FirmAgent.shock_bucket(last, std)
            eps = 1.0 + min(step / decay, 1.0) * (0.05 - 1.0)
            data = []
            for ag in agents:
                if not ag.alive:
                    continue
                s = FirmAgent.state_index(FirmAgent.cash_bucket(ag.cash_ratio), sb)
                a = ag.act(s, eps)
                p = ACTION_PROFILES[a]
                data.append((ag, s, a, p["base_return"] + p["shock_beta"] * shock, p["shock_beta"]))
            if interaction and data:
                liq = LIQ_DRAG * sum(1 for d in data if d[0].cash_ratio < 0.6) / len(data)
            else:
                liq = 0.0
            lsys = float(np.mean([-d[3] for d in data])) if data else 0.0
            cvar_sys = max(lsys, 0.0) * 2.5          # heuristic systemic proxy
            newly = 0
            for ag, s, a, pr, beta in data:
                ret = pr - liq
                ag.cash_ratio = max(ag.cash_ratio * (1 + ret), 0.0)
                reward = ret - lam1 * beta * cvar_shock - LAMBDA2 * cvar_sys if risk_aware else ret
                chosen[a][1] += 1
                if ag.cash_ratio <= BANKRUPTCY:
                    reward -= 1.0
                    ag.alive = False
                    newly += 1
                    bankruptcies += 1
                    chosen[a][0] += 1
                s_next = FirmAgent.state_index(FirmAgent.cash_bucket(ag.cash_ratio),
                                               FirmAgent.shock_bucket(shock, std))
                ag.update(s, a, reward, s_next)
            if interaction and newly:
                contagion += 1
                for ag in agents:
                    if ag.alive:
                        ag.cash_ratio *= (1 - CONTAGION)
            last = shock
            step += 1
    return agents, {"chosen": chosen, "bankruptcies": bankruptcies, "contagion": contagion}


def fragility(agents, seed, shocks, std, intensities, n_trials):
    rng = np.random.default_rng(seed)
    per_int = {m: [] for m in intensities}
    for m in intensities:
        for _ in range(n_trials):
            losses = []
            for ag in agents:
                cash, last = 1.0, 0.0
                for _ in range(EPISODE_LENGTH):
                    shock = rng.choice(shocks) * m
                    s = FirmAgent.state_index(FirmAgent.cash_bucket(cash), FirmAgent.shock_bucket(last, std))
                    a = int(np.argmax(ag.Q[s]))
                    p = ACTION_PROFILES[a]
                    cash = max(cash * (1 + p["base_return"] + p["shock_beta"] * shock), 0.0)
                    last = shock
                    if cash <= 0.01:
                        break
                losses.append(1 - cash)
            per_int[m].append(float(np.mean(losses)))
    means = [np.mean(per_int[m]) for m in intensities]
    idx = float(np.mean(np.gradient(np.gradient(means, intensities), intensities)))
    rb = np.random.default_rng(0)
    boots = []
    for _ in range(500):
        rm = [np.mean(rb.choice(per_int[m], size=n_trials, replace=True)) for m in intensities]
        boots.append(np.mean(np.gradient(np.gradient(rm, intensities), intensities)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return idx, float(lo), float(hi)


def replay(agents, window, std, intensity):
    finals = []
    for ag in agents:
        cash, last, alive = 1.0, 0.0, True
        for shock in window:
            if not alive:
                break
            sc = shock * intensity
            s = FirmAgent.state_index(FirmAgent.cash_bucket(cash), FirmAgent.shock_bucket(last, std))
            a = int(np.argmax(ag.Q[s]))
            p = ACTION_PROFILES[a]
            cash = max(cash * (1 + p["base_return"] + p["shock_beta"] * sc), 0.0)
            if cash <= BANKRUPTCY:
                alive = False
            last = sc
        finals.append(cash)
    return float(np.mean(finals))


def table1(seeds, n_ep, shocks, std, cvar, intensities, n_trials, tag):
    rows = []
    for sd in seeds:
        t0 = time.time()
        neu, _ = train(sd, False, n_ep, shocks, std, cvar)
        awa, _ = train(sd + 1000, True, n_ep, shocks, std, cvar)
        fn = fragility(neu, sd + 2000, shocks, std, intensities, n_trials)
        fa = fragility(awa, sd + 3000, shocks, std, intensities, n_trials)
        rows.append(dict(seed=sd, neutral=fn[0], n_lo=fn[1], n_hi=fn[2], aware=fa[0], a_lo=fa[1], a_hi=fa[2]))
        print(f"[{tag}] seed {sd}: neutral {fn[0]:+.3f} [{fn[1]:+.2f},{fn[2]:+.2f}]  aware {fa[0]:+.3f} [{fa[1]:+.2f},{fa[2]:+.2f}]  ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["aware_lower"] = df["aware"] < df["neutral"]
    summ = dict(mean_neutral=df.neutral.mean(), sd_neutral=df.neutral.std(),
                mean_aware=df.aware.mean(), sd_aware=df.aware.std(),
                aware_lower=int(df.aware_lower.sum()), n_seeds=len(df))
    print(f"[{tag}] SUMMARY", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}, flush=True)
    return df, summ


def make_fig(csv_path, out_path):
    """Strip plot of the fragility index across seeds (symmetric-log axis)."""
    d = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    rng = np.random.default_rng(0)
    for i, (col, name, color) in enumerate([("neutral", "risk-neutral", "#c0392b"), ("aware", "risk-aware", "#27ae60")]):
        y = d[col].values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, color=color, alpha=0.75, s=28)
        ax.hlines(np.median(y), i - 0.25, i + 0.25, color="black", lw=2)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_yscale("symlog", linthresh=0.5)
    lo, hi = float(d[["neutral", "aware"]].min().min()), float(d[["neutral", "aware"]].max().max())
    ax.set_ylim(lo * 2 if lo < 0 else lo - 1, hi * 2 if hi > 0 else hi + 1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["risk-neutral", "risk-aware"])
    ax.set_ylabel("fragility index (symmetric-log axis)")
    ax.set_title(f"Fragility index across {len(d)} seeds (black bar = median)")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--parts", default="BCD", help="which parts to run: any of B (Table 1), C (replay, behaviour, interaction)")
    ap.add_argument("--nseeds", type=int, default=5, help="number of seeds for Table 1")
    ap.add_argument("--seed-start", type=int, default=1, help="first seed (to run Table 1 in chunks)")
    ap.add_argument("--make-fig", default=None, help="only build the fragility figure from an existing Table 1 CSV")
    args = ap.parse_args()
    if args.make_fig:
        make_fig(args.make_fig, "results/fragility_strip.png")
        return
    quick = args.quick
    n_ep_multi, n_ep_single = (15, 20) if quick else (150, 300)
    seeds = [1, 2] if quick else list(range(args.seed_start, args.seed_start + args.nseeds))
    n_trials = 3 if quick else 25
    intensities = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

    fx = pd.read_csv("data/usd_irr_daily.csv", parse_dates=["date"])
    fx["r"] = np.log(fx["usd_sell"]).diff()
    fx = fx.dropna(subset=["r"]).reset_index(drop=True)
    shocks = fx["r"].values
    std = float(shocks.std())
    out = {}

    # A. EVT statistics
    g_abs, g_loss = fit_gpd(np.abs(shocks)), fit_gpd(-shocks)
    cvar_std = cvar_from_gpd(g_loss, 0.95)
    out["A"] = dict(n_returns=int(len(shocks)), excess_kurtosis=float(stats.kurtosis(shocks)),
                    xi_abs=float(g_abs["xi"]), xi_loss=float(g_loss["xi"]), sigma_loss=float(g_loss["sigma"]),
                    u_loss=float(g_loss["u"]), cvar95=float(cvar_std))
    print("A", {k: round(v, 4) if isinstance(v, float) else v for k, v in out["A"].items()}, flush=True)

    # B. Table 1 (five seeds)
    tag = f"n{len(seeds)}_s{seeds[0]}"
    df1 = None
    if "B" in args.parts:
      df1, s1 = table1(seeds, n_ep_multi, shocks, std, cvar_std, intensities, n_trials, "B")
      df1.to_csv(f"results/table1_fragility_{tag}.csv", index=False)
      out["B"] = {k: float(v) if not isinstance(v, int) else v for k, v in s1.items()}
    if args.sensitivity and "B" in args.parts:
        old_cvar = 0.0296
        df2, s2 = table1(seeds, n_ep_multi, shocks, std, old_cvar, intensities, n_trials, "B-earlier-CVaR")
        df2.to_csv(f"results/table1_fragility_earlier_cvar_{tag}.csv", index=False)
        out["B_sens"] = {k: float(v) if not isinstance(v, int) else v for k, v in s2.items()}

    if "C" not in args.parts:
        json.dump(out, open(f"results/reproduce_results_{args.parts}_{tag}.json", "w"), indent=2, default=float)
        print("DONE", flush=True)
        return
    # C and D1. Single seed (42): behaviour and crisis replay
    neu, st_n = train(42, False, n_ep_single, shocks, std, cvar_std)
    awa, st_a = train(42 + 1000, True, n_ep_single, shocks, std, cvar_std)
    def dist(ags):
        return pd.Series([a.dominant_strategy() for a in ags]).value_counts().reindex(ACTION_NAMES, fill_value=0).to_dict()
    out["D1"] = dict(dominant_neutral=dist(neu), dominant_aware=dist(awa),
                     aggressive_chosen_neutral=st_n["chosen"][2][1], aggressive_chosen_aware=st_a["chosen"][2][1],
                     bankruptcies_neutral=st_n["bankruptcies"], bankruptcies_aware=st_a["bankruptcies"])
    print("D1", out["D1"], flush=True)

    wins = {"2018": ("2018-05-01", "2018-11-30"), "2025": ("2025-06-01", "2025-09-30")}
    mults = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    out["C"] = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, (a, b)) in zip(axes, wins.items()):
        w = fx[(fx["date"] >= a) & (fx["date"] <= b)]["r"].values
        vn = [replay(neu, w, std, m) for m in mults]
        va = [replay(awa, w, std, m) for m in mults]
        cross = next((m for m, x, y in zip(mults, vn, va) if y >= x), None)
        out["C"][name] = dict(days=int(len(w)), neutral=vn, aware=va, first_aware_ge_neutral=cross,
                              at_1x=dict(neutral=vn[1], aware=va[1]))
        ax.plot(mults, vn, "o-", label="risk-neutral", color="#c0392b")
        ax.plot(mults, va, "o-", label="risk-aware", color="#27ae60")
        ax.set_title(f"{name} window"); ax.set_xlabel("shock intensity multiplier"); ax.set_ylabel("mean final cash ratio"); ax.legend()
        print("C", name, out["C"][name]["days"], "days; first intensity with aware>=neutral:", cross,
              "; at 1x neutral/aware:", round(vn[1], 3), round(va[1], 3), flush=True)
    plt.tight_layout(); plt.savefig("results/crossover.png", dpi=150); plt.close()

    # D2. Interaction channels (risk-aware agents)
    _, st_fix = train(42 + 1000, True, n_ep_single, shocks, std, cvar_std, interaction=True)
    _, st_ann = train(42 + 1000, True, n_ep_single, shocks, std, cvar_std, annealed=True, interaction=True, imbalanced=True)
    out["D2"] = dict(no_channels=dict(bankruptcies=st_a["bankruptcies"]),
                     channels_fixed_lambda=dict(bankruptcies=st_fix["bankruptcies"], contagion_steps=st_fix["contagion"]),
                     channels_annealed_imbalanced=dict(bankruptcies=st_ann["bankruptcies"], contagion_steps=st_ann["contagion"]))
    print("D2", out["D2"], flush=True)

    # Figure for Table 1
    import os
    if df1 is None and os.path.exists(f"results/table1_fragility_{tag}.csv"):
        df1 = pd.read_csv(f"results/table1_fragility_{tag}.csv")
    if df1 is not None:
      fig, ax = plt.subplots(figsize=(8, 4.5))
      x = np.arange(len(df1))
      ax.bar(x - 0.2, df1.neutral, 0.4, yerr=[df1.neutral - df1.n_lo, df1.n_hi - df1.neutral], capsize=3, label="risk-neutral", color="#c0392b")
      ax.bar(x + 0.2, df1.aware, 0.4, yerr=[df1.aware - df1.a_lo, df1.a_hi - df1.aware], capsize=3, label="risk-aware", color="#27ae60")
      ax.axhline(0, color="gray", lw=0.8); ax.set_xticks(x); ax.set_xticklabels([f"Seed {s}" for s in df1.seed])
      ax.set_ylabel("fragility index"); ax.legend(); plt.tight_layout(); plt.savefig(f"results/fragility_{tag}.png", dpi=150); plt.close()

    json.dump(out, open(f"results/reproduce_results_{args.parts}_{tag}.json", "w"), indent=2, default=float)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
