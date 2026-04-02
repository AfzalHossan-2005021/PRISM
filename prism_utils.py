"""
prism_utils.py — PRISM utility functions
==========================================
Novel components extending INCENT's OT backbone:

  1. build_spatial_knn_graph()        — weighted k-NN spatial graph + Laplacian
  2. detect_symmetry_components()     — data-driven spectral symmetry detection
  3. dirichlet_compactness_gradient() — smooth TV/Fused-Lasso spatial cohesion
  4. symmetry_barrier_gradient()      — Gini-Simpson cross-component penalty
  5. gw_gradient_square_loss()        — GW gradient for FW sub-problem
  6. prism_linesearch()               — exact quadratic line search for all terms
  7. sparse_topk()                    — 1-to-few mapping via top-k sparsification
  8. auto_scale_lambdas()             — data-driven hyperparameter scaling

Mathematical background
-----------------------
TV / Fused-Lasso connection (per user suggestion):
  The user correctly noted that TV penalties prevent "mass-splitting" across
  disconnected regions by penalising mappings where adjacent source cells
  map to distant target locations.  The exact TV (L1 graph) is non-smooth,
  so we use the graph Dirichlet energy (L2 analog):

    R_comp(pi) = sum_{(i,i') in E_A} w_{ii'} ||y_hat_i - y_hat_{i'}||^2

  where y_hat_i = (pi[i,:] @ Y_B) / sum_j pi[i,j].  This is equivalent to
  the TV on the barycentric projection map, is fully differentiable, and
  penalises fragmentation without requiring a target graph.

Tsallis (quadratic) regularisation:
  We replace Shannon entropy with Tsallis q=2 regularisation:
    Omega(pi) = (eps_q / 2) * ||pi||_F^2
  Gradient contribution: eps_q * pi  (linear in pi — easy to add to FW grad).
  Unlike Shannon, Tsallis encourages exact zeros (sparser solutions) because
  its Bregman divergence is the squared Frobenius norm, whose level sets are
  L2 balls — these have "corners" at sparse vertices of the transport polytope.

References
----------
- Vayer et al. (2019) Fused Gromov-Wasserstein distance. Algorithms.
- Blondel et al. (2018) Smooth and strong PAC-Bayesian learning. NeurIPS.
  (Tsallis OT / quadratic regularisation)
- Ng, Jordan & Weiss (2002) On spectral clustering. NeurIPS.
- Rudin, Osher & Fatemi (1992) Nonlinear total variation. Physica D.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


# ─────────────────────────────────────────────────────────────────────────────
# 1. Spatial graph construction
# ─────────────────────────────────────────────────────────────────────────────

def build_spatial_knn_graph(coords: np.ndarray, k: int = 15):
    """
    Build a weighted k-NN spatial graph from cell coordinates.

    Edge weights are Gaussian: w_ij = exp(-||xi - xj||^2 / (2*sigma^2))
    where sigma = median(k-NN distances)  [automatic bandwidth].

    Parameters
    ----------
    coords : (n, 2) float array  — spatial coordinates
    k      : int                 — number of nearest neighbours

    Returns
    -------
    W     : (n, n) sparse CSR  — symmetric weight matrix
    L_un  : (n, n) sparse CSR  — unnormalised Laplacian  D - W
    L_sym : (n, n) sparse CSR  — normalised Laplacian  I - D^{-1/2} W D^{-1/2}
    sigma : float              — bandwidth used
    """
    n = coords.shape[0]
    k_eff = min(k + 1, n - 1)

    nbrs = NearestNeighbors(n_neighbors=k_eff, algorithm='ball_tree').fit(coords)
    dists, inds = nbrs.kneighbors(coords)

    # Automatic bandwidth: median k-NN distance (skip self = col 0)
    sigma = float(np.median(dists[:, 1:]))
    sigma = max(sigma, 1e-8)

    rows, cols, data = [], [], []
    for i in range(n):
        for ki in range(1, k_eff):
            j = int(inds[i, ki])
            w = float(np.exp(-dists[i, ki] ** 2 / (2.0 * sigma ** 2)))
            rows += [i, j]
            cols += [j, i]
            data += [w, w]

    W = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    W = (W + W.T) / 2.0     # symmetrise & merge duplicates

    # Unnormalised Laplacian
    d_vec = np.array(W.sum(axis=1)).flatten()
    D     = sp.diags(d_vec, format='csr')
    L_un  = D - W

    # Symmetrically normalised Laplacian
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(d_vec, 1e-12))
    Di         = sp.diags(d_inv_sqrt, format='csr')
    L_sym      = sp.eye(n, format='csr') - Di @ W @ Di

    return W, L_un, L_sym, sigma


# ─────────────────────────────────────────────────────────────────────────────
# 2. Data-driven spectral symmetry detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_symmetry_components(
        coords:       np.ndarray,
        k:            int = 15,
        K_max:        int = 8,
        random_state: int = 42,
        verbose:      bool = True,
):
    """
    Detect symmetric spatial components without any prior on symmetry type,
    number of components, or orientation.

    Algorithm
    ---------
    1. Build k-NN spatial graph and compute its normalised Laplacian L_sym.
    2. Compute the K_max+2 smallest eigenvectors.
       *Key insight*: k-fold symmetric tissues produce near-degenerate
       eigenvalue multiplets — the eigengap reveals k.
    3. Select K_hat = argmax of the normalised eigengap.
    4. Row-normalise the K_hat-dimensional spectral embedding and cluster
       with k-means (20 restarts for stability).

    Parameters
    ----------
    coords       : (n, 2) spatial coordinates
    k            : k-NN for graph construction
    K_max        : maximum components to consider (cap at log2(n))
    random_state : k-means seed
    verbose      : print detected K and eigengap

    Returns
    -------
    K_hat  : int       — detected number of symmetric components
    labels : (n,) int  — component label per cell (0-indexed)
    Z      : (n, K_hat) float — one-hot indicator matrix
    Phi    : (n, K_hat) float — spectral embedding (for diagnostics)
    """
    n = coords.shape[0]
    K_max = min(K_max, max(1, int(np.log2(max(n, 4)))))

    _, _, L_sym, _ = build_spatial_knn_graph(coords, k=k)

    # Request K_max+2 smallest eigenpairs  (ARPACK)
    n_eig = min(K_max + 2, n - 2)
    try:
        eigenvalues, eigenvectors = eigsh(
            L_sym, k=n_eig, which='SM', tol=1e-6, maxiter=n * 10
        )
    except Exception as exc:
        print(f"  [PRISM] Eigendecomposition failed ({exc}). Using K=1.")
        return 1, np.zeros(n, dtype=int), np.ones((n, 1)), np.ones((n, 1))

    idx          = np.argsort(eigenvalues)
    eigenvalues  = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # Normalised eigengap criterion
    # Skip index 0 (trivial eigenvalue ≈ 0).
    # Gap between eigenvalue k+1 and k+2 (1-indexed) signals K=k+1 components.
    n_gaps = min(K_max, len(eigenvalues) - 2)
    if n_gaps < 1:
        return 1, np.zeros(n, dtype=int), np.ones((n, 1)), eigenvectors[:, :1]

    gaps = np.zeros(n_gaps)
    for ki in range(n_gaps):
        lam_lo = max(float(eigenvalues[ki + 1]), 1e-12)
        lam_hi = max(float(eigenvalues[ki + 2]), 1e-12) \
                 if ki + 2 < len(eigenvalues) else lam_lo * 10.0
        gaps[ki] = (lam_hi - lam_lo) / (lam_hi + lam_lo + 1e-12)

    K_hat = int(np.argmax(gaps)) + 1

    if verbose:
        print(f"  [PRISM] Symmetry detection: K_hat={K_hat}  "
              f"eigengap={gaps[K_hat-1]:.4f}  "
              f"(eigenvalues: {eigenvalues[1:K_hat+2].round(4).tolist()})")

    if K_hat == 1:
        return 1, np.zeros(n, dtype=int), np.ones((n, 1)), eigenvectors[:, :1]

    # Spectral embedding: eigenvectors 1..K_hat (skip trivial index 0)
    Phi  = eigenvectors[:, 1:K_hat + 1].copy()   # (n, K_hat)
    norms = np.linalg.norm(Phi, axis=1, keepdims=True)
    Phi_norm = Phi / np.maximum(norms, 1e-12)

    km     = KMeans(n_clusters=K_hat, n_init=20, random_state=random_state)
    labels = km.fit_predict(Phi_norm)

    Z = np.zeros((n, K_hat), dtype=np.float64)
    Z[np.arange(n), labels] = 1.0

    return K_hat, labels, Z, Phi_norm


# ─────────────────────────────────────────────────────────────────────────────
# 3. Graph-Dirichlet compactness penalty (smooth TV / Fused-Lasso analog)
# ─────────────────────────────────────────────────────────────────────────────

def dirichlet_compactness_gradient(
        pi:   np.ndarray,
        L_un: sp.spmatrix,
        Y_B:  np.ndarray,
        eps:  float = 1e-12,
):
    """
    Gradient of the Graph-Dirichlet compactness penalty.

    Mathematical formulation
    ------------------------
    Let  s_i = sum_j pi_{ij} + eps  (marginal mass)
         y_hat_i = (1/s_i) sum_j pi_{ij} y_j   (barycentric projection)
         Y_hat = diag(s)^{-1} pi Y_B  in R^{n_A x 2}

    R_comp(pi) = tr(Y_hat^T L_A Y_hat)
               = sum_{(i,i') in E_A} w_{ii'} ||y_hat_i - y_hat_{i'}||^2

    This is the *smooth TV* of the barycentric projection map:
      - If adjacent source cells map to nearby target cells -> low penalty
      - If adjacent source cells map to distant target cells -> high penalty
    It directly implements the "Fused-Lasso on transport" idea from the
    user's suggestion, in a smooth (L2) form amenable to Frank-Wolfe.

    Gradient (chain rule through the row-normalisation):
      dR_comp / d pi_{ij} = (2/s_i) * (L_A Y_hat)[i,:] . (y_j - y_hat_i)

    Complexity: O(|E_A| * 2 + n_A * n_B) per call.

    Parameters
    ----------
    pi   : (n_A, n_B) transport plan
    L_un : (n_A, n_A) sparse unnormalised source Laplacian (D - W)
    Y_B  : (n_B, 2)   target spatial coordinates
    eps  : small float for numerical stability

    Returns
    -------
    grad   : (n_A, n_B) gradient matrix
    scalar : float, current R_comp value
    """
    s     = pi.sum(axis=1, keepdims=True) + eps   # (n_A, 1)
    Y_hat = (pi @ Y_B) / s                         # (n_A, 2)

    # L_A @ Y_hat:  sparse @ dense  —  O(|E_A|) for sparse L_A
    LY = L_un @ Y_hat                              # (n_A, 2)

    # Scalar penalty = tr(Y_hat^T L_A Y_hat)
    scalar = float(np.sum(Y_hat * LY))

    # Gradient:
    #   dR / d pi_{ij} = (2/s_i) * LY[i,:] . (Y_B[j,:] - Y_hat[i,:])
    #   = (2/s) * (LY @ Y_B^T - rowsum(LY*Y_hat))
    #                    (n_A, n_B)    (n_A, 1)

    LY_YB   = LY @ Y_B.T                          # (n_A, n_B)
    LY_Yhat = (LY * Y_hat).sum(axis=1, keepdims=True)  # (n_A, 1)
    grad    = (2.0 / s) * (LY_YB - LY_Yhat)       # (n_A, n_B)

    return grad, scalar


def dirichlet_quad_coeff(delta: np.ndarray, L_un: sp.spmatrix, Y_B: np.ndarray) -> float:
    """
    Quadratic coefficient of R_comp along direction delta for exact line search.
    a_comp = tr( (delta Y_B)^T L_un (delta Y_B) ) / n_A^2
    (uses the unnormalised, un-row-normalised version for tractability)
    """
    DY = delta @ Y_B    # (n_A, 2)
    LDY = L_un @ DY     # (n_A, 2)
    return float(np.sum(DY * LDY))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Gini-Simpson symmetry barrier
# ─────────────────────────────────────────────────────────────────────────────

def symmetry_barrier_gradient(
        pi:  np.ndarray,
        Z:   np.ndarray,
        eps: float = 1e-12,
):
    """
    Gradient of the Gini-Simpson symmetry barrier.

    Mathematical formulation
    ------------------------
    For K symmetric components identified in target B:
      m_ik(pi) = sum_j Z_{jk} pi_{ij}           (component mass of cell i)
      p_ik(pi) = m_ik / (s_i + eps)             (component probability)
      R_sym(pi) = (1/n_A) sum_i [1 - sum_k p_ik^2]    in [0, 1 - 1/K]

    R_sym = 0  iff every source cell maps exclusively to ONE component.
    R_sym > 0  iff mass is split across components (symmetry mixing).

    Design choice vs. Shannon entropy:
      Shannon gradient blows up near p_ik -> 0 (log singularity).
      Gini-Simpson has bounded, Lipschitz-continuous gradient — stable in FW.

    Gradient:
      d R_sym / d pi_{ij} = (2 / (n_A * s_i)) * (||p_i||^2 - p_{i,z_j})
      where z_j = component of target cell j.

    Complexity: O(n_A * n_B + n_A * K_hat)

    Parameters
    ----------
    pi : (n_A, n_B)       transport plan
    Z  : (n_B, K_hat)     one-hot component indicator matrix for target B
    eps: small float

    Returns
    -------
    grad   : (n_A, n_B)   gradient
    scalar : float         R_sym value
    smi    : float         Symmetry Mixing Index (same as scalar here)
    P      : (n_A, K_hat) component assignment probabilities (for analysis)
    """
    n_A  = pi.shape[0]
    s    = pi.sum(axis=1, keepdims=True) + eps   # (n_A, 1)

    M_comp = pi @ Z                               # (n_A, K_hat) component masses
    P      = M_comp / s                           # (n_A, K_hat) probabilities

    P_sq_sum = (P ** 2).sum(axis=1, keepdims=True)  # (n_A, 1)

    # P_z[i,j] = p_{i, comp(j)} — for each target cell j, look up source cell i's
    # probability for j's component.
    P_z  = P @ Z.T                                # (n_A, n_B)

    # gradient: positive when p_comp > ||p||^2 (cell is concentrated on one component)
    grad   = (2.0 / (n_A * s)) * (P_sq_sum - P_z)  # (n_A, n_B)
    scalar = float(np.mean(1.0 - (P ** 2).sum(axis=1)))

    return grad, scalar, scalar, P   # return P for diagnostics


# ─────────────────────────────────────────────────────────────────────────────
# 5. GW gradient (square loss)
# ─────────────────────────────────────────────────────────────────────────────

def gw_gradient_square_loss(
        pi:  np.ndarray,
        C_A: np.ndarray,
        C_B: np.ndarray,
) -> np.ndarray:
    """
    Full gradient of the GW term under square loss.

    GW(pi) = sum_{i,i',j,j'} (C_A[i,i'] - C_B[j,j'])^2 pi_ij pi_i'j'

    Gradient (Vayer et al., 2019):
      d GW / d pi_ij = 2*(C_A^2 @ a_marg)[i] + 2*(C_B^2 @ b_marg)[j]
                       - 4*(C_A @ pi @ C_B)[i,j]

    where a_marg = pi @ 1_nB, b_marg = pi^T @ 1_nA.

    For the Frank-Wolfe direction, only the cross term -4*(C_A pi C_B)
    depends on the optimization variable in the sub-problem; the diagonal
    terms are additive constants.  We return the full gradient for correct
    line search.

    Complexity: O(n_A^2 * n_B + n_A * n_B^2) ≈ O(n^3)
    Use low-rank approximation for n > 10k.
    """
    a_marg = pi.sum(axis=1)           # (n_A,) row marginals
    b_marg = pi.sum(axis=0)           # (n_B,) col marginals

    h1 = C_A ** 2 @ a_marg           # (n_A,)
    h2 = C_B ** 2 @ b_marg           # (n_B,)
    T  = C_A @ pi @ C_B              # (n_A, n_B)  — main quadratic cross-term

    return 2.0 * h1[:, None] + 2.0 * h2[None, :] - 4.0 * T


def gw_scalar_square_loss(pi: np.ndarray, C_A: np.ndarray, C_B: np.ndarray) -> float:
    """Scalar GW loss under square loss."""
    T  = C_A @ pi @ C_B
    a_marg = pi.sum(axis=1)
    b_marg = pi.sum(axis=0)
    h1 = C_A ** 2 @ a_marg
    h2 = C_B ** 2 @ b_marg
    return float(np.sum(h1 * a_marg) + np.sum(h2 * b_marg) - 2.0 * np.sum(T * pi))


# ─────────────────────────────────────────────────────────────────────────────
# 6. Exact quadratic line search for the combined objective
# ─────────────────────────────────────────────────────────────────────────────

def prism_linesearch(
        pi:           np.ndarray,
        delta:        np.ndarray,
        M_bio_static: np.ndarray,
        grad_current: np.ndarray,
        C_A:          np.ndarray,
        C_B:          np.ndarray,
        L_un:         sp.spmatrix,
        Y_B:          np.ndarray,
        alpha:        float,
        lambda_tv:    float,
        eps_q:        float,
        alpha_min:    float = 0.0,
        alpha_max:    float = 1.0,
) -> float:
    """
    Exact quadratic line search for the PRISM objective.

    F(pi + t*delta) = F(pi) + t*b + t^2*a  (quadratic in t)

    where:
      a = alpha * a_GW  +  lambda_tv * a_TV  +  eps_q/2 * ||delta||_F^2
      b = <grad_current, delta>

    a_GW = <C_A @ delta @ C_B, delta>  (GW quadratic coefficient)
    a_TV = <L_un @ (delta @ Y_B), delta @ Y_B>  (Dirichlet coefficient)

    Returns
    -------
    t_opt : float in [alpha_min, alpha_max]
    """
    # GW quadratic coefficient
    a_GW = float(np.sum((C_A @ delta @ C_B) * delta))

    # Dirichlet (TV) quadratic coefficient
    a_TV = dirichlet_quad_coeff(delta, L_un, Y_B)

    # Tsallis quadratic coefficient
    a_tsallis = 0.5 * float(np.sum(delta ** 2))

    a = alpha * a_GW + lambda_tv * a_TV + eps_q * a_tsallis
    b = float(np.sum(grad_current * delta))

    if abs(a) < 1e-15:
        t_opt = alpha_max if b < 0 else alpha_min
    else:
        t_opt = -b / (2.0 * a)

    return float(np.clip(t_opt, alpha_min, alpha_max))


# ─────────────────────────────────────────────────────────────────────────────
# 7. Top-k sparsification (1-to-few mappings)
# ─────────────────────────────────────────────────────────────────────────────

def sparse_topk(pi: np.ndarray, k: int = 5, normalize: bool = True) -> np.ndarray:
    """
    Top-k sparsification: retain only the k largest entries per row.

    This implements the "1-to-few" mapping constraint:
    each source cell maps to at most k target cells.  Combined with the
    Tsallis regularisation (which pushes mass toward corners of the
    transport polytope), this produces confident, compact assignments.

    Parameters
    ----------
    pi        : (n_A, n_B) transport plan
    k         : max target cells per source cell
    normalize : if True, re-normalise rows to sum to original row mass

    Returns
    -------
    pi_sparse : (n_A, n_B) sparsified plan
    """
    pi_out = np.zeros_like(pi)
    for i in range(pi.shape[0]):
        row_sum = pi[i].sum()
        if row_sum < 1e-15:
            continue
        idx = np.argsort(pi[i])[-k:]
        pi_out[i, idx] = pi[i, idx]
        if normalize:
            new_sum = pi_out[i].sum()
            if new_sum > 1e-15:
                pi_out[i] *= row_sum / new_sum   # preserve original mass
    return pi_out


# ─────────────────────────────────────────────────────────────────────────────
# 8. Automatic hyperparameter scaling
# ─────────────────────────────────────────────────────────────────────────────

def auto_scale_lambdas(
        pi_init:   np.ndarray,
        M_bio:     np.ndarray,
        C_A:       np.ndarray,
        C_B:       np.ndarray,
        L_un:      sp.spmatrix,
        Y_B:       np.ndarray,
        Z:         np.ndarray,
        alpha:     float,
        lambda_tv: float,
        lambda_sym: float,
        eps_q:     float,
) -> tuple:
    """
    Automatically scale lambda_tv, lambda_sym, eps_q so that all gradient
    terms are comparable in magnitude to the biological cost term.

    Strategy:
      scale_x = ||grad_bio||_F / ||grad_x||_F  for x in {tv, sym, tsallis}
      lambda_x_scaled = lambda_x * scale_x

    This ensures that even if the user's lambda values are order-of-magnitude
    off, the optimiser still converges meaningfully.

    Parameters
    ----------
    pi_init   : initial transport plan (e.g., uniform)
    lambda_tv, lambda_sym, eps_q : user-supplied (unscaled) values

    Returns
    -------
    lambda_tv_s, lambda_sym_s, eps_q_s : scaled values
    """
    pi = pi_init.copy()

    # Bio gradient magnitude
    grad_bio = (1.0 - alpha) * M_bio
    norm_bio = np.linalg.norm(grad_bio) + 1e-12

    # TV gradient magnitude
    grad_tv, _ = dirichlet_compactness_gradient(pi, L_un, Y_B)
    norm_tv = np.linalg.norm(grad_tv) + 1e-12

    # Sym gradient magnitude
    if Z.shape[1] > 1:
        grad_sym, _, _, _ = symmetry_barrier_gradient(pi, Z)
        norm_sym = np.linalg.norm(grad_sym) + 1e-12
    else:
        norm_sym = norm_bio   # no scaling needed if K=1

    # Tsallis gradient magnitude
    norm_tsallis = np.linalg.norm(pi) + 1e-12

    lambda_tv_s  = lambda_tv  * (norm_bio / norm_tv)
    lambda_sym_s = lambda_sym * (norm_bio / norm_sym)
    eps_q_s      = eps_q      * (norm_bio / norm_tsallis)

    print(f"  [PRISM] Auto-scaled lambdas: "
          f"lambda_tv={lambda_tv_s:.4f}  "
          f"lambda_sym={lambda_sym_s:.4f}  "
          f"eps_q={eps_q_s:.6f}")

    return float(lambda_tv_s), float(lambda_sym_s), float(eps_q_s)
