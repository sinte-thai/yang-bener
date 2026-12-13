import numpy as np
from scipy.linalg import null_space, orth, lu


def incidence(n_nodes, edges):
    """Ruas u→v: keluar dari u (−1), masuk ke v (+1)."""
    A = np.zeros((n_nodes, len(edges)))
    for j, (u, v) in enumerate(edges):
        A[u, j] = -1.0
        A[v, j] = 1.0
    return A


def analyze(A, b):
    rA = int(np.linalg.matrix_rank(A))
    rAb = int(np.linalg.matrix_rank(np.column_stack([A, b])))
    N = null_space(A)
    if rA < rAb:
        status = "none"
    elif N.shape[1] == 0:
        status = "unique"
    else:
        status = "infinite"
    return {"status": status, "rA": rA, "rAb": rAb, "N": N,
            "x_p": np.linalg.pinv(A) @ b}


def task1_dependency(A):
    """Tugas 1: rank, basis kolom, dan relasi dari ruang null."""
    rA = int(np.linalg.matrix_rank(A))
    return {"rank": rA, "nullity": A.shape[1] - rA,
            "null": null_space(A), "col_basis": orth(A)}


def task5_eigen(A):
    """Tugas 5: nilai eigen, vektor eigen, dan cek diagonalisasi."""
    vals, P = np.linalg.eig(A)
    diagonalizable = np.linalg.matrix_rank(P) == A.shape[0]
    D = np.linalg.inv(P) @ A @ P if diagonalizable else None
    return {"vals": vals, "P": P, "diagonalizable": diagonalizable, "D": D}


def task7_lu(A):
    P, L, U = lu(A)
    sv = np.linalg.svd(A, compute_uv=False)
    zero_pivots = [i for i in range(min(U.shape)) if abs(U[i, i]) < 1e-9]
    return {"L": L, "U": U, "sv": sv, "zero_pivots": zero_pivots,
            "zeros": int(A.size - np.count_nonzero(A))}
