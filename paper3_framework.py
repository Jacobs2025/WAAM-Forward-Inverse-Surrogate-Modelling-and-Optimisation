"""Paper 3: forward surrogate, inverse warm start and bounded optimisation, evaluated retrospectively
with condition-disjoint folds on the Tier A cohorts. Run after tiers.py."""
import json, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.ensemble import GradientBoostingRegressor as GBR
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")
X = ["voltage_V", "wfs_setpoint", "travel_speed_mm_min", "ctwd_mm"]
cs = pd.read_csv("data/processed_ER70S6_tiered.csv"); ss = pd.read_csv("data/processed_316LSi_tiered.csv")
COH = {"ER70S-6": (cs[cs.tier == "A"].reset_index(drop=True), ["h_mean_mm", "h_var_mm2"]),
       "316LSi": (ss[ss.tier == "A"].reset_index(drop=True), ["h_mean_mm", "w_mean_mm"])}
def gpr(): return GPR(C(1.0) * RBF([1.0] * 4, (1e-2, 1e2)) + WhiteKernel(0.1, (1e-4, 1)), normalize_y=True, n_restarts_optimizer=2, random_state=42)
fwd_res, inv_res, opt_rows = [], [], []
for mat, (d, Y) in COH.items():
    g = d.groupby(X).ngroup().values; Xv = d[X].values; Yv = d[Y].values
    # ---- forward model comparison (condition-disjoint) ----
    P = {m: np.zeros_like(Yv) for m in ("baseline", "linear", "GBR", "GPR")}
    folds = list(GroupKFold(5).split(Xv, groups=g))
    for tr, te in folds:
        mu, sd = Xv[tr].mean(0), Xv[tr].std(0); Z = (Xv - mu) / sd
        for q in range(len(Y)):
            P["baseline"][te, q] = DummyRegressor().fit(Z[tr], Yv[tr, q]).predict(Z[te])
            P["linear"][te, q] = LinearRegression().fit(Z[tr], Yv[tr, q]).predict(Z[te])
            P["GBR"][te, q] = GBR(random_state=42).fit(Z[tr], Yv[tr, q]).predict(Z[te])
            P["GPR"][te, q] = gpr().fit(Z[tr], Yv[tr, q]).predict(Z[te])
    for m, p in P.items():
        for q, t in enumerate(Y):
            fwd_res.append(dict(material=mat, output=t, model=m, n=len(d), settings=len(set(g)), r2=r2_score(Yv[:, q], p[:, q]), mae=mean_absolute_error(Yv[:, q], p[:, q]),
                                mape=100 * np.mean(np.abs(Yv[:, q] - p[:, q]) / np.abs(Yv[:, q]).clip(1e-3))))
    floor = P["GPR"]
    # ---- inverse + optimisation, one held-out fold at a time ----
    for tr, te in folds:
        mu, sd = Xv[tr].mean(0), Xv[tr].std(0); Z = (Xv - mu) / sd
        ym, ys = Yv[tr].mean(0), Yv[tr].std(0); Yn = (Yv - ym) / ys
        f = [gpr().fit(Z[tr], Yn[tr, q]) for q in range(len(Y))]
        ginv = [GBR(random_state=42).fit(Yn[tr], Z[tr, j]) for j in range(4)]
        lo, hi = Z[tr].min(0), Z[tr].max(0)
        fwd = lambda z: np.array([m.predict(z.reshape(1, -1))[0] for m in f])
        for i in te:
            yd = Yn[i]; z0 = np.clip(np.array([m.predict(yd.reshape(1, -1))[0] for m in ginv]), lo, hi)
            J = lambda z: 0.5 * np.sum((yd - fwd(z)) ** 2)
            r = minimize(J, z0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=200))
            relerr = lambda z: 100 * np.abs((Yv[i] - (fwd(z) * ys + ym)) / Yv[i])
            # measured-geometry baseline: reuse the recipe of the training run whose measured geometry is closest
            nn = tr[np.argmin(np.sum((Yn[tr] - yd) ** 2, 1))]
            dist = np.min(np.linalg.norm(Z[tr] - r.x, axis=1))
            for q, t in enumerate(Y):
                opt_rows.append(dict(material=mat, run=d.exp_id[i], output=t, inverse_init_err_pct=relerr(z0)[q], optimised_err_pct=relerr(r.x)[q],
                    gpr_held_out_err_pct=100 * abs(Yv[i, q] - floor[i, q]) / abs(Yv[i, q]), nearest_measured_recipe_err_pct=100 * abs(Yv[i, q] - Yv[nn, q]) / abs(Yv[i, q]),
                    dist_to_nearest_training_setting=dist, iters=r.nit))
            inv_res.append(dict(material=mat, run=d.exp_id[i], **{f"true_{c}": Z[i, j] for j, c in enumerate(X)}, **{f"init_{c}": z0[j] for j, c in enumerate(X)}, **{f"opt_{c}": r.x[j] for j, c in enumerate(X)}))
fr, orr, ir = pd.DataFrame(fwd_res), pd.DataFrame(opt_rows), pd.DataFrame(inv_res)
inv_r2 = []
for mat in COH:
    q = ir[ir.material == mat]
    for c in X:
        inv_r2.append(dict(material=mat, input=c, r2_init=r2_score(q[f"true_{c}"], q[f"init_{c}"]), r2_opt=r2_score(q[f"true_{c}"], q[f"opt_{c}"])))
fr.to_csv("results/p3_forward.csv", index=False); orr.to_csv("results/p3_optimisation.csv", index=False); pd.DataFrame(inv_r2).to_csv("results/p3_inverse_r2.csv", index=False)
summ = orr.groupby(["material", "output"])[["inverse_init_err_pct", "optimised_err_pct", "gpr_held_out_err_pct", "nearest_measured_recipe_err_pct"]].median().round(2)
summ.to_csv("results/p3_summary_median_err.csv")
pd.set_option("display.width", 200); print(fr.round(3).to_string(index=False)); print(summ); print(pd.DataFrame(inv_r2).round(2).to_string(index=False))
print(orr.groupby("material")[["dist_to_nearest_training_setting", "iters"]].median().round(2))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
for a, (mat, t) in zip(ax, (("ER70S-6", "h_mean_mm"), ("316LSi", "h_mean_mm"), ("316LSi", "w_mean_mm"))):
    q = orr[(orr.material == mat) & (orr.output == t)]
    a.boxplot([q.inverse_init_err_pct, q.optimised_err_pct, q.gpr_held_out_err_pct, q.nearest_measured_recipe_err_pct], showfliers=False, tick_labels=["Inverse\ninit.", "After\noptim.", "Surrogate\nheld-out", "Nearest\nrecipe"])
    a.set_title(f"{mat} {t.split('_')[0]}", fontsize=8); a.tick_params(labelsize=6); a.set_yscale("log")
ax[0].set_ylabel("Relative error (%)", fontsize=7); fig.tight_layout(); fig.savefig("results/p3_fig_errors.pdf"); plt.close()
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for a, (mat, t) in zip(ax, (("ER70S-6", "h_mean_mm"), ("316LSi", "h_mean_mm"), ("316LSi", "w_mean_mm"))):
    d, Y = COH[mat]; g = d.groupby(X).ngroup().values; q = Y.index(t)
    Xv = d[X].values; pr = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(Xv, groups=g):
        mu, sd = Xv[tr].mean(0), Xv[tr].std(0); pr[te] = gpr().fit((Xv[tr] - mu) / sd, d[t].values[tr]).predict((Xv[te] - mu) / sd)
    a.scatter(d[t], pr, s=8, c="#14284B", alpha=.7); lo_, hi_ = min(d[t].min(), pr.min()), max(d[t].max(), pr.max()); a.plot([lo_, hi_], [lo_, hi_], "--", c="#B8902F")
    a.set_title(f"{mat} {t.split('_')[0]} (GPR)", fontsize=8); a.set_xlabel("Measured", fontsize=7); a.set_ylabel("Out-of-fold", fontsize=7); a.tick_params(labelsize=6)
fig.tight_layout(); fig.savefig("results/p3_fig_forward.pdf"); plt.close()
