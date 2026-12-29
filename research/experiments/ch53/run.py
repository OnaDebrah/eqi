"""Reproducible synthetic regime-clustering illustration for Chapter 53.

This is a methods demonstration, not market evidence. Only NumPy and Matplotlib
are required. The experiment compares k-means and diagonal Gaussian mixtures on
two known latent volatility states using common seeded replications.
"""
from __future__ import annotations

import json
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/qie-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
SEED = 530054
REPS = 20
N = 500


def kmeans(x, k=2, seed=0, iterations=100):
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iterations):
        labels = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
        new = np.array([x[labels == j].mean(axis=0) if np.any(labels == j) else x[rng.integers(len(x))] for j in range(k)])
        if np.allclose(new, centers):
            break
        centers = new
    return labels


def gmm_diag(x, k=2, seed=0, iterations=150):
    rng = np.random.default_rng(seed)
    mu = x[rng.choice(len(x), size=k, replace=False)].copy()
    var = np.tile(x.var(axis=0) + 1e-5, (k, 1))
    weight = np.ones(k) / k
    for _ in range(iterations):
        logp = np.log(weight + 1e-15)[None, :] - 0.5 * (np.log(2*np.pi*var).sum(axis=1)[None, :] + (((x[:, None, :] - mu[None, :, :])**2)/var[None, :, :]).sum(axis=2))
        logp -= logp.max(axis=1, keepdims=True)
        resp = np.exp(logp); resp /= resp.sum(axis=1, keepdims=True)
        nk = resp.sum(axis=0) + 1e-10
        weight = nk / len(x)
        mu = (resp.T @ x) / nk[:, None]
        var = (resp.T @ (x*x)) / nk[:, None] - mu*mu
        var = np.maximum(var, 1e-4)
    return resp.argmax(axis=1)


def ari(a, b):
    # Adjusted Rand index, implemented from contingency counts.
    _, ai = np.unique(a, return_inverse=True); _, bi = np.unique(b, return_inverse=True)
    tab = np.zeros((ai.max()+1, bi.max()+1), dtype=np.int64)
    np.add.at(tab, (ai, bi), 1)
    choose2 = lambda z: z*(z-1)/2
    nij = choose2(tab).sum(); rows = choose2(tab.sum(axis=1)).sum(); cols = choose2(tab.sum(axis=0)).sum(); total = choose2(len(a))
    expected = rows*cols/total if total else 0
    maximum = 0.5*(rows+cols)
    return float((nij-expected)/(maximum-expected)) if maximum != expected else 1.0


def pca2(x):
    xc = x - x.mean(axis=0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:2].T, s*s/(s*s).sum(), vt


def main():
    rng = np.random.default_rng(SEED)
    records = []
    sample = None
    for rep in range(REPS):
        # Two Gaussian states in volatility/correlation summary space. The labels
        # are hidden from fitting and used only after clustering for evaluation.
        z = rng.integers(0, 2, N)
        centers = np.array([[-0.65, -0.45, 0.65], [0.75, 0.55, -0.60]])
        scales = np.array([[0.55, 0.60, 0.45], [0.75, 0.55, 0.65]])
        x = centers[z] + rng.normal(size=(N, 3))*scales[z]
        mean = x.mean(axis=0); std = x.std(axis=0); xs = (x-mean)/std
        km = kmeans(xs, seed=SEED+rep)
        gm = gmm_diag(xs, seed=SEED+1000+rep)
        records.append({"replication": rep, "kmeans_ari": ari(z, km), "gmm_diagonal_ari": ari(z, gm)})
        if rep == 0: sample = (x, z, xs, km, gm)

    x,z,xs,km,gm = sample
    coords, evr, _ = pca2(xs)
    fig, ax = plt.subplots(1, 2, figsize=(10,4.2), constrained_layout=True)
    for state, label, color in [(0,"Latent state 0","#3b6ea8"),(1,"Latent state 1","#d17a22")]:
        m=z==state
        ax[0].scatter(xs[m,0],xs[m,1],s=13,alpha=.55,label=label,c=color,edgecolors="none")
        ax[1].scatter(coords[m,0],coords[m,1],s=13,alpha=.55,label=label,c=color,edgecolors="none")
    ax[0].set(title="Observed synthetic feature space",xlabel="Volatility proxy (standardized units)",ylabel="Correlation proxy (standardized units)")
    ax[1].set(title="PCA projection",xlabel=f"PC1 ({evr[0]:.0%} variance)",ylabel=f"PC2 ({evr[1]:.0%} variance)")
    ax[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"regime_pca.pdf",bbox_inches="tight"); plt.close(fig)

    vals=np.array([[r["kmeans_ari"],r["gmm_diagonal_ari"]] for r in records])
    fig, ax=plt.subplots(figsize=(6.3,4.0),constrained_layout=True)
    ax.boxplot([vals[:,0],vals[:,1]],tick_labels=["K-means","Diagonal GMM"],showmeans=True)
    ax.axhline(0,color="0.45",lw=1,ls="--")
    ax.set(ylabel="Adjusted Rand index",title="Recovery of known synthetic states across seeded replications",ylim=(-.15,1.05))
    fig.savefig(OUT/"recovery_comparison.pdf",bbox_inches="tight"); plt.close(fig)
    diff=vals[:,1]-vals[:,0]
    dmean=float(diff.mean()); dsd=float(diff.std(ddof=1)); half=2.093024*dsd/np.sqrt(REPS)
    results={"experiment_id":"C53-REGIME-02","status":"executed","seed":SEED,"replications":REPS,"observations_per_replication":N,"data":"Synthetic Gaussian volatility/correlation proxy features with two known latent states; labels hidden during fitting.","models":["K-means (k=2, Euclidean)","Diagonal-covariance Gaussian mixture (EM, k=2)"],"metric":"Adjusted Rand index (ARI); label-permutation invariant, 1 is exact recovery, 0 is chance-adjusted agreement.","results":{"kmeans_mean_ari":float(vals[:,0].mean()),"kmeans_sd_ari":float(vals[:,0].std(ddof=1)),"gmm_diag_mean_ari":float(vals[:,1].mean()),"gmm_diag_sd_ari":float(vals[:,1].std(ddof=1)),"paired_difference_gmm_minus_kmeans":dmean,"paired_difference_sd":dsd,"paired_difference_t95_ci":[dmean-half,dmean+half]},"replications_detail":records,"limitations":"A controlled synthetic illustration only. The DGP is Gaussian and stationary; no market data, temporal dependence, selection uncertainty, economic utility, or live performance is represented."}
    (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results["results"],indent=2))

if __name__ == "__main__": main()
