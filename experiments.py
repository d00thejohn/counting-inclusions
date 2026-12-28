"""Computations of Section 5. The results are stored in results/ and used by make_figures.py.

    python experiments.py main [N]         25 configurations with M = 40 (only those with N inclusions)
    python experiments.py order            one configuration with N = 5 and M = 12, 20, 28, 36
    python experiments.py single N SEED    a new random configuration, printed only
"""
import os
import sys
import time
import numpy as np
from counting import Shape, cgpt_matrices, probes, HPDBarrier, counting_eigenvalues, count_rule

R = 1.0
RMIN, RMAX = 0.12, 0.18   # outer radius of every inclusion, independent of N
DMIN = 0.25               # minimal distance between inclusions
RBOX = 0.85               # inclusions lie in |z| <= RBOX


def random_shape(rng, center, rout):
    kind = rng.choice(["disk", "ellipse", "star"])
    rot = rng.uniform(0, 2 * np.pi)
    if kind == "disk":
        return Shape("ellipse", center, 0.0, a=rout, b=rout)
    if kind == "ellipse":
        return Shape("ellipse", center, rot, a=rout, b=rout * rng.uniform(0.5, 0.8))
    eps = rng.uniform(0.08, 0.2)
    k = int(rng.integers(2, 5))
    return Shape("star", center, rot, r0=rout / (1 + eps), eps=eps, k=k)


def boundary_points(s, n=400):
    return s.eval(2 * np.pi * np.arange(n) / n)[0]


def random_config(N, rng):
    while True:
        shapes = []
        for _ in range(N):
            for _ in range(2000):
                rout = rng.uniform(RMIN, RMAX)
                rc = (RBOX - rout) * np.sqrt(rng.uniform())
                c = rc * np.exp(2j * np.pi * rng.uniform())
                s = random_shape(rng, c, rout)
                b = boundary_points(s)
                if np.abs(b).max() > RBOX:
                    continue
                if all(np.abs(b[:, None] - boundary_points(o)[None]).min() >= DMIN for o in shapes):
                    shapes.append(s)
                    break
            else:
                break
        if len(shapes) == N:
            break
    nhigh = int(np.ceil(N / 2))
    sig = np.concatenate([np.exp(rng.uniform(np.log(2), np.log(10), nhigh)),
                          np.exp(rng.uniform(np.log(0.1), np.log(0.5), N - nhigh))])
    rng.shuffle(sig)
    return shapes, sig


def run(shapes, sig, M, n=96):
    """Solve the HPD problem and compute the counting eigenvalues."""
    t0 = time.time()
    d = cgpt_matrices(shapes, sig, n, M, R)
    Rk, Ik = probes(d["A"])
    P = HPDBarrier(Rk, Ik)
    x, info = P.solve()
    eta = counting_eigenvalues(P.H(x), d["Dq"])
    ev = np.linalg.eigvalsh(Rk[0])
    out = dict(eta=eta, t=x[2 * M], x=x, minrel=P.min_rel_eig(x), herm0=d["herm0"],
               indefinite=bool(ev[0] < 0 < ev[-1]), newton=info["newton"],
               log=np.array(P.log, float), time=time.time() - t0, A=d["A"])
    print(f"  t = {out['t']:.4f}, Nhat = {count_rule(eta, M)}, {out['time']:.0f} s, "
          f"eta_2, ..., eta_8 = {np.array2string(eta[1:8], precision=3)}", flush=True)
    return out


def check_nodes(shapes, sig, M, out, n=256):
    """Relative changes of the matrices and of the counting eigenvalues with n nodes."""
    d = cgpt_matrices(shapes, sig, n, M, R)
    relA = np.abs(d["A"] - out["A"]).max() / np.abs(out["A"]).max()
    eta = counting_eigenvalues(HPDBarrier(*probes(d["A"])).H(out["x"]), d["Dq"])
    return relA, np.max(np.abs(eta[1:] / out["eta"][1:] - 1))


def save_config(fn, shapes, sig):
    np.savez(fn, kinds=[s.kind for s in shapes], centers=[s.c for s in shapes],
             rots=[s.rot for s in shapes], pars=[repr(s.par) for s in shapes], sig=sig)


def main(only=None, M=40):
    rng = np.random.default_rng(2026)
    for N in range(1, 6):
        for i in range(5):
            shapes, sig = random_config(N, rng)   # always drawn, so that the seed fixes all of them
            if only not in (None, N):
                continue
            print(f"N = {N}, configuration {i}", flush=True)
            out = run(shapes, sig, M)
            relA, releta = check_nodes(shapes, sig, M, out)
            keys = ("eta", "t", "minrel", "herm0", "indefinite", "time", "newton", "log")
            np.savez(f"results/main_N{N}_{i}.npz", relA=relA, releta=releta, **{k: out[k] for k in keys})
            save_config(f"results/main_N{N}_{i}_geom.npz", shapes, sig)


def order():
    shapes, sig = random_config(5, np.random.default_rng(7))
    save_config("results/order_geom.npz", shapes, sig)
    for M in (12, 20, 28, 36):
        print(f"M = {M}", flush=True)
        out = run(shapes, sig, M)
        np.savez(f"results/order_M{M}.npz", **{k: out[k] for k in ("eta", "t", "minrel", "log")})


def single(N, seed, M=40):
    shapes, sig = random_config(N, np.random.default_rng(seed))
    print("conductivities", np.round(sig, 3))
    run(shapes, sig, M)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    mode, args = (sys.argv[1] if len(sys.argv) > 1 else ""), [int(a) for a in sys.argv[2:]]
    if mode == "main":
        main(*args)
    elif mode == "order":
        order()
    elif mode == "single" and len(args) == 2:
        single(*args)
    else:
        print(__doc__)
