"""Figures 1 and 2 and the numbers quoted in Section 5, from the files stored in results/."""
import ast
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from counting import Shape, count_rule

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "serif", "mathtext.fontset": "cm"})
M = 40
CMAP = plt.get_cmap("RdBu_r")
NORM = LogNorm(0.1, 10)


def load_geom(fn):
    g = np.load(fn)
    shapes = [Shape(str(k), c, r, **ast.literal_eval(str(p)))
              for k, c, r, p in zip(g["kinds"], g["centers"], g["rots"], g["pars"])]
    return shapes, g["sig"]


def draw(ax, shapes, sig, title=None):
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), "k--", lw=0.6)
    for s, sg in zip(shapes, sig):
        z = s.eval(th)[0]
        ax.fill(z.real, z.imag, color=CMAP(NORM(sg)), ec="k", lw=0.5)
    ax.set_aspect("equal"); ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.axis("off")
    if title:
        ax.set_title(title)


def colorbar(fig, cax):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, ticks=[0.1, 1, 10])
    cb.ax.set_yticklabels(["0.1", "1", "10"]); cb.ax.minorticks_off()
    cb.set_label(r"$\sigma_j$", labelpad=1)


def fig_counting(show=0):
    """Top: the configuration of the blue curve. Bottom: counting eigenvalues of all five."""
    fig = plt.figure(figsize=(6.5, 3.25))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.35], hspace=0.12, wspace=0.12,
                          left=0.085, right=0.925, top=0.93, bottom=0.13)
    first = None
    for N in range(1, 6):
        top = fig.add_subplot(gs[0, N - 1])
        draw(top, *load_geom(f"results/main_N{N}_{show}_geom.npz"), f"$N={N}$")
        ax = fig.add_subplot(gs[1, N - 1], sharey=first)
        first = first or ax
        jmax = min(2 * N + 6, 14)
        j = np.arange(2, jmax + 1)
        for i in range(5):
            if i != show:
                eta = np.load(f"results/main_N{N}_{i}.npz")["eta"][1:jmax]
                ax.plot(j, eta, "-", color="0.6", lw=0.8, marker="o", ms=2)
        eta = np.load(f"results/main_N{N}_{show}.npz")["eta"][1:jmax]
        ax.plot(j, eta, "-", color="C0", lw=1.2)
        ax.plot(j[j <= N], eta[j <= N], "o", color="C0", ms=3)
        ax.plot(j[j > N], eta[j > N], "o", mfc="white", mec="C0", ms=3)
        ax.axvline(N + 0.5, color="k", ls="--", lw=0.6)
        ax.set_yscale("log"); ax.set_xlabel("$j$")
        ax.set_xticks(range(2, jmax + 1, 2 if jmax <= 10 else 4))
        if N > 1:
            ax.tick_params(labelleft=False)
    first.set_ylabel(r"$\eta_j^{(M)}$")
    p = top.get_position()
    colorbar(fig, fig.add_axes([0.935, p.y0 + 0.02, 0.013, p.height - 0.04]))
    fig.savefig("fig_counting.pdf", bbox_inches="tight")
    return fig


def fig_order():
    """Left: counting eigenvalues for increasing M. Right: the fixed configuration."""
    fig = plt.figure(figsize=(5.4, 2.2))
    cfg = fig.add_axes([0.58, 0.17, 0.32, 0.78])
    draw(cfg, *load_geom("results/order_geom.npz"))
    colorbar(fig, fig.add_axes([0.925, 0.25, 0.015, 0.62]))
    ax = fig.add_axes([0.09, 0.17, 0.45, 0.78])
    Ms = (12, 20, 28, 36)
    cols = plt.get_cmap("Blues")(np.linspace(0.45, 1, len(Ms)))
    j = np.arange(2, 9)
    for Mo, c, mk in zip(Ms, cols, "osD^"):
        eta = np.load(f"results/order_M{Mo}.npz")["eta"][1:8]
        ax.plot(j, eta, "-", marker=mk, color=c, ms=3, lw=1, label=f"$M={Mo}$")
    ax.axvline(5.5, color="k", ls="--", lw=0.6)
    ax.set_yscale("log"); ax.set_xlabel("$j$"); ax.set_ylabel(r"$\eta_j^{(M)}$")
    ax.legend(frameon=False, loc="lower right")
    fig.savefig("fig_order.pdf", bbox_inches="tight")
    return fig


def numbers():
    """Numbers quoted in Section 5."""
    runs = {(N, i): np.load(f"results/main_N{N}_{i}.npz") for N in range(1, 6) for i in range(5)}
    gap = [r["eta"][N] / r["eta"][N - 1] for (N, i), r in runs.items() if N > 1]
    later = [r["eta"][j] / r["eta"][j - 1] for (N, i), r in runs.items() for j in range(N + 1, M // 2 + 1)]
    print(f"M = {M}, 25 configurations")
    print(f"  smallest t:                                        {min(r['t'] for r in runs.values()):.4f}")
    print(f"  smallest eta_(N+1)/eta_N for N >= 2:               {min(gap):.3f}")
    print(f"  largest eta_(j+1)/eta_j for N < j <= M/2:          {max(later):.3f}")
    for f in (3.1, 5, 6.1):
        ok = sum(count_rule(r["eta"], M, f) == N for (N, i), r in runs.items())
        print(f"  factor {f}: N recovered in {ok} of 25 configurations")
    print(f"  largest relative change of the matrices with 256 nodes: {max(r['relA'] for r in runs.values()):.1e}")
    print("Fixed configuration with N = 5")
    for Mo in (12, 20, 28, 36):
        e = np.load(f"results/order_M{Mo}.npz")["eta"]
        print(f"  M = {Mo}: eta_5 = {e[4]:.2f}, eta_6 = {e[5]:.2f}, Nhat = {count_rule(e, Mo)}")


if __name__ == "__main__":
    fig_counting()
    fig_order()
    numbers()
