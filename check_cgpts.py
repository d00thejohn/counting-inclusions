"""Second CGPTs of a disk against the exact values, and the matrices of Appendix B against the monomial basis."""
import numpy as np
from counting import Shape, discretize, nystrom_matrix, arnoldi, cgpt_matrices, probes


def second_cgpts(shapes, sigma, K, n=96):
    """K x K matrix of the second CGPTs in the monomial basis."""
    Z, NU, KAP, W, IDX = discretize(shapes, n)
    A = nystrom_matrix(Z, NU, KAP, W, IDX, np.asarray(sigma, float))
    k = np.arange(1, K + 1)
    P = Z[:, None] ** k                                                  # z^m
    phi = np.linalg.solve(A, k * np.conj(Z[:, None] ** (k - 1) * NU[:, None]))   # h = conj(z)^m
    return (phi * W[:, None]).T @ P


def error(X, Y):
    return np.abs(X - Y).max() / np.abs(Y).max()


# disk of radius r centered at the origin: N_mm = 4 pi m r^(2m) (sigma - 1)/(sigma + 1)
r, sigma, K = 0.6, 3.0, 10
m = np.arange(1, K + 1)
exact = np.diag(4 * np.pi * m * r ** (2 * m) * (sigma - 1) / (sigma + 1))
print(f"disk, relative error: {error(second_cgpts([Shape('ellipse', 0, 0, a=r, b=r)], [sigma], K), exact):.1e}")

# two inclusions: T* R_k T and T* I_k T, computed in the monomial basis, against cgpt_matrices
shapes = [Shape("ellipse", 0.3 + 0.1j, 0.4, a=0.2, b=0.12), Shape("star", -0.35 - 0.2j, 1.0, r0=0.15, eps=0.15, k=3)]
sigma, M = [4.0, 0.3], 8
m = np.arange(1, 2 * M + 1)
Nt = second_cgpts(shapes, sigma, 2 * M) / (4 * np.pi * np.outer(m, m))
d = cgpt_matrices(shapes, sigma, 96, M)
Rk, Ik = probes(d["A"])
Z = discretize(shapes, 96)[0]
T = np.linalg.lstsq(np.vander(Z, M, increasing=True), arnoldi(Z, M)[0][:, :M], rcond=None)[0]
err = []
for k in range(M):
    X, Y = Nt[:M, k:k + M], Nt[k:k + M, :M]
    err.append(error(Rk[k], T.conj().T @ (X + Y) / 2 @ T))
    if k > 0:                                                            # I_0 = 0
        err.append(error(Ik[k], T.conj().T @ (X - Y) / 2j @ T))
print(f"two inclusions, largest relative error of the matrices: {max(err):.1e}")
D = np.diag(np.arange(1, M), 1)
print(f"two inclusions, error of the differentiation matrix: {np.abs(np.linalg.solve(T, D @ T) - d['Dq']).max():.1e}")
