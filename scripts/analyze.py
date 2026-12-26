"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}.
Arms: dense (D), wht2_tern_w256 (W1), wht2_tern_w512 (W2), wht2_tern_w1024 (W4), lowrank_w1024 (L). Metric: CIFAR-100 test accuracy (%) after the last epoch, 10 seeds.
Gap G = acc(D) - acc(W1) (measured here; E000030 measured 3.90 pp).
Confirmatory family (Holm over 2, one-sided Welch-Satterthwaite):
  T1 recovery:   c = acc(W4) - 0.5 acc(D) - 0.5 acc(W1) ; H0: c <= 0 (the 4x head recovers at most half of the gap); rejecting shows it recovers more than half. Requires G > 0 (otherwise T1 is void and reported as such).
  T2 low rank:   acc(W4) - acc(L) ; H0: Delta <= 1.0 pp; rejecting shows the 4x head beats the parameter-matched low-rank head by more than 1 pp.
H1 is supported if both are rejected at Holm-adjusted alpha 0.05 (and G > 0).
Exploratory (uncorrected): the same recovery contrast for W2, accuracy of every arm, head weights, seconds per run, Welch differences W2-W1, W4-W1, W4-D, W4-W2."""
import json, math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
ARMS = ["dense", "wht2_tern_w256", "wht2_tern_w512", "wht2_tern_w1024", "lowrank_w1024"]
ALPHA = 0.05


def load(arm, key="acc"):
    return np.array([json.loads(p.read_text())[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))], dtype=float)


def contrast(cells, w, h0=0.0):
    """Linear contrast sum w_a mean_a, Welch-Satterthwaite; returns estimate, se, df, one-sided p for H0: contrast <= h0."""
    est = sum(c * cells[a].mean() for a, c in w.items())
    v = {a: c * c * cells[a].var(ddof=1) / len(cells[a]) for a, c in w.items()}
    se = math.sqrt(sum(v.values()))
    df = se ** 4 / sum(vv ** 2 / (len(cells[a]) - 1) for a, vv in v.items())
    t = (est - h0) / se
    return est, se, df, float(stats.t.sf(t, df))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    cells = {a: load(a) for a in ARMS}
    div = {a: int(load(a, "diverged").sum()) for a in ARMS}
    secs = {a: float(load(a, "train_seconds").mean()) for a in ARMS}
    out = {"arms": {}}
    L = ["| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        x = cells[a]; ci = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
        L.append(f"| {a} | {len(x)} | {x.mean():.2f} ± {x.std(ddof=1):.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {secs[a]:.0f} | {div[a]} |")
        out["arms"][a] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "ci95": [float(ci[0]), float(ci[1])], "seconds": secs[a], "diverged": div[a]}
    G = cells["dense"].mean() - cells["wht2_tern_w256"].mean()
    e1, se1, df1, p1 = contrast(cells, {"wht2_tern_w1024": 1, "dense": -0.5, "wht2_tern_w256": -0.5})
    e2, se2, df2, p2 = contrast(cells, {"wht2_tern_w1024": 1, "lowrank_w1024": -1}, h0=1.0)
    adj = holm([p1, p2])
    r_frac = (cells["wht2_tern_w1024"].mean() - cells["wht2_tern_w256"].mean()) / G if G > 0 else float("nan")
    t1 = (adj[0] < ALPHA) and G > 0; t2 = adj[1] < ALPHA
    L += ["", f"Gap of the width-256 ternary WHT head to the dense head: G = {G:+.2f} pp (E000030: 3.90 pp). Fraction of the gap recovered by the 4x head: {r_frac:.2f}.", "",
          "Confirmatory (one-sided Welch-Satterthwaite, Holm over 2)", "", "| Test | estimate (pp) | 95% CI (two-sided) | df | p (raw, one-sided) | p (Holm) | result |", "|---|---|---|---|---|---|---|"]
    for name, (e, se, df, p), pa, ok, h0 in (("T1 recovery: W4 - 0.5 D - 0.5 W1 > 0", (e1, se1, df1, p1), adj[0], t1, 0.0), ("T2 W4 - low-rank > 1.0 pp", (e2, se2, df2, p2), adj[1], t2, 1.0)):
        tc = stats.t.ppf(0.975, df)
        L.append(f"| {name} | {e:+.2f} | [{e - tc * se:+.2f}, {e + tc * se:+.2f}] | {df:.1f} | {p:.4g} | {pa:.4g} | {'rejected: shown' if ok else 'not rejected'} |")
    h1 = t1 and t2
    L += ["", "H1 (both T1 and T2): " + ("**supported**" if h1 else "**not supported**") + (" (G <= 0: T1 void)" if G <= 0 else ""), ""]
    out["confirmatory"] = {"gap_G": float(G), "fraction_recovered": float(r_frac), "T1": {"est": float(e1), "p_holm": float(adj[0]), "shown": bool(t1)}, "T2": {"est": float(e2), "p_holm": float(adj[1]), "shown": bool(t2)}, "H1": bool(h1)}
    e3, se3, df3, p3 = contrast(cells, {"wht2_tern_w512": 1, "dense": -0.5, "wht2_tern_w256": -0.5})
    L += ["Exploratory (uncorrected)", "", f"- 2x head recovery contrast W2 - 0.5 D - 0.5 W1 = {e3:+.2f} pp (one-sided p = {p3:.4g}); fraction of the gap recovered by the 2x head: {(cells['wht2_tern_w512'].mean() - cells['wht2_tern_w256'].mean()) / G:.2f}" if G > 0 else "Exploratory", ""]
    L += ["| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw, two-sided) |", "|---|---|---|---|---|"]
    for a, b in (("wht2_tern_w512", "wht2_tern_w256"), ("wht2_tern_w1024", "wht2_tern_w256"), ("wht2_tern_w1024", "wht2_tern_w512"), ("wht2_tern_w1024", "dense"), ("lowrank_w1024", "wht2_tern_w256"), ("lowrank_w1024", "dense")):
        x, y = cells[a], cells[b]; est, se, df, _ = contrast({a: x, b: y}, {a: 1, b: -1}); tc = stats.t.ppf(0.975, df)
        sp = math.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        L.append(f"| {a} - {b} | {est:+.2f} | [{est - tc * se:+.2f}, {est + tc * se:+.2f}] | {est / sp:+.2f} | {2 * stats.t.sf(abs(est / se), df):.4g} |")
    (RES / "summary.json").write_text(json.dumps(out, indent=1))
    (RES / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
