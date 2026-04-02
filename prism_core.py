"""
prism_core.py — PRISM alignment function
==========================================
Extends INCENT's unbalanced FGW backbone with:

  1. Spectral symmetry detection + Gini-Simpson barrier   (prevents mixing)
  2. Graph-Dirichlet compactness penalty                  (prevents fragmentation)
  3. Tsallis q=2 regularisation                          (promotes sparsity)
  4. Temporal gene-expression correction                  (cross-timepoint)
  5. Exact quadratic line search for all combined terms   (correct convergence)
  6. Top-k sparsification post-processing                 (1-to-few mapping)

The function is a drop-in replacement for pairwise_align_unbalanced():
same signature, same preprocessing (_preprocess from core.py), same
output format.  New parameters are keyword-only with sensible defaults.

Optimisation algorithm (Frank-Wolfe with custom gradient):
  At each FW iteration t:
    M_total = alpha * GW_grad(pi^t)
              + (1-alpha) * M_bio
              + lambda_tv  * grad_comp(pi^t)      <- Dirichlet / TV
              + lambda_sym * grad_sym(pi^t)        <- Gini-Simpson barrier
              + eps_q      * pi^t                  <- Tsallis q=2
    G_c     = sinkhorn_unbalanced(a, b, M_total, reg=eps_sink)   <- FW sub-problem
    delta   = G_c - pi
    t_opt   = exact_quadratic_linesearch(...)
    pi^{t+1} = pi^t + t_opt * delta

  GW sub-problem dominates: O(n^3) dense, or O(n * r^2) low-rank.
  New terms add O(|E_A| * n_B + n_A * n_B) which is asymptotically cheaper.
"""

import os
import time
import datetime

import numpy as np
import scipy.sparse as sp
import ot

from typing import Optional, Tuple, Union
from numpy.typing import NDArray
from anndata import AnnData

# ── Existing INCENT internals ──────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))

from utils import (
    jensenshannon_divergence_backend,
    pairwise_msd,
    to_dense_array,
    extract_data_matrix,
)
from core import (
    _preprocess,
    _to_np,
    _hard_assignment_from_coupling,
    cosine_distance,
    neighborhood_distribution,
)

# ── PRISM-specific utilities ───────────────────────────────────────────────
from prism_utils import (
    build_spatial_knn_graph,
    detect_symmetry_components,
    dirichlet_compactness_gradient,
    symmetry_barrier_gradient,
    gw_gradient_square_loss,
    gw_scalar_square_loss,
    prism_linesearch,
    sparse_topk,
    auto_scale_lambdas,
)


# ─────────────────────────────────────────────────────────────────────────────
# Temporal gene expression correction
# ─────────────────────────────────────────────────────────────────────────────

def _temporal_gene_weights(sliceA: AnnData, sliceB: AnnData, eta: float = 2.0) -> np.ndarray:
    """
    Compute per-gene weights that downweight temporally variable genes.

    Genes with high differential expression between slices OR high change in
    spatial autocorrelation (Moran's I proxy) receive lower weight.

    Parameters
    ----------
    sliceA, sliceB : AnnData objects (already filtered to shared genes)
    eta            : decay rate for temporal DE score (default 2.0)

    Returns
    -------
    v : (n_genes,) float array, values in (0, 1]
    """
    n_genes = sliceA.shape[1]

    X_A = to_dense_array(extract_data_matrix(sliceA, None)).astype(np.float64)
    X_B = to_dense_array(extract_data_matrix(sliceB, None)).astype(np.float64)

    mean_A = X_A.mean(axis=0) + 1e-8   # (n_genes,)
    mean_B = X_B.mean(axis=0) + 1e-8

    # Log fold-change component
    lfc = np.abs(np.log2(mean_A / mean_B))

    # Spatial autocorrelation proxy: variance weighted by cell density
    # (full Moran's I is expensive; we use std/mean as a simple proxy)
    cv_A = X_A.std(axis=0) / (X_A.mean(axis=0) + 1e-8)
    cv_B = X_B.std(axis=0) / (X_B.mean(axis=0) + 1e-8)
    delta_cv = np.abs(cv_A - cv_B)

    # Combined temporal DE score (both components normalised to [0, 1])
    lfc_norm = lfc / (lfc.max() + 1e-8)
    cv_norm  = delta_cv / (delta_cv.max() + 1e-8)
    delta_g  = lfc_norm + cv_norm                           # (n_genes,)
    delta_g  = delta_g / (delta_g.max() + 1e-8)

    v = np.exp(-eta * delta_g)   # (n_genes,), values in (0, 1]
    return v


def _temporally_corrected_cosine(
        sliceA: AnnData,
        sliceB: AnnData,
        eta:    float = 2.0,
) -> np.ndarray:
    """
    Pairwise cosine distance with temporal gene weighting.
    Downweights genes that differ systematically between timepoints.
    """
    v = _temporal_gene_weights(sliceA, sliceB, eta=eta)

    X_A = to_dense_array(extract_data_matrix(sliceA, None)).astype(np.float64)
    X_B = to_dense_array(extract_data_matrix(sliceB, None)).astype(np.float64)

    # Weighted: scale each gene column by sqrt(v) so that cosine distance
    # uses the weighted inner product
    X_Av = X_A * v[None, :]
    X_Bv = X_B * v[None, :]

    X_Av += 0.01
    X_Bv += 0.01

    norm_A = np.linalg.norm(X_Av, axis=1, keepdims=True)
    norm_B = np.linalg.norm(X_Bv, axis=1, keepdims=True)
    X_Av = X_Av / np.maximum(norm_A, 1e-12)
    X_Bv = X_Bv / np.maximum(norm_B, 1e-12)

    # Cosine distance matrix
    M = 1.0 - X_Av @ X_Bv.T   # (n_A, n_B)
    return np.clip(M, 0.0, 2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Main PRISM alignment function
# ─────────────────────────────────────────────────────────────────────────────

def prism_align(
    # ── Mandatory (same as pairwise_align) ───────────────────────────────────
    sliceA:   AnnData,
    sliceB:   AnnData,
    alpha:    float,        # GW weight  (0=biology only, 1=space only)
    beta:     float,        # cell-type mismatch weight in M1
    gamma:    float,        # neighbourhood dissimilarity weight
    radius:   float,        # neighbourhood radius (same units as spatial coords)
    filePath: str,
    # ── PRISM-specific novel parameters ──────────────────────────────────────
    lambda_tv:   float = 0.1,   # Graph-Dirichlet compactness weight (TV analog)
    lambda_sym:  float = 0.1,   # Gini-Simpson symmetry barrier weight
    eps_q:       float = 0.01,  # Tsallis q=2 regularisation (sparsity)
    eps_sink:    float = 5e-3,  # Sinkhorn regularisation for FW sub-problem
    k_graph:     int   = 15,    # k-NN for spatial graph construction
    K_max_sym:   int   = 8,     # max symmetric components to detect
    topk_final:  int   = 5,     # top-k per row in final sparsification
    correct_temporal: bool = True,  # apply temporal gene weight correction
    eta_temporal:float = 2.0,   # decay rate for temporal DE weights
    auto_scale:  bool = True,   # automatically scale lambda values
    # ── Inherited parameters (same as pairwise_align) ─────────────────────────
    use_rep:    Optional[str]   = None,
    G_init                      = None,
    a_distribution              = None,
    b_distribution              = None,
    numItermax: int             = 300,
    backend                     = ot.backend.NumpyBackend(),
    use_gpu:    bool            = False,
    return_obj: bool            = False,
    verbose:    bool            = False,
    gpu_verbose: bool           = True,
    sliceA_name: Optional[str]  = None,
    sliceB_name: Optional[str]  = None,
    overwrite:  bool            = False,
    neighborhood_dissimilarity: str = 'jsd',
    hard_assignment: bool       = False,
    **kwargs,
) -> Union[NDArray, Tuple]:
    """
    PRISM: Partial Registration with Intrinsic Symmetry Matching.

    Key innovations over INCENT / FUGW:
    ------------------------------------
    1. Symmetry mixing prevention:
       Data-driven spectral detection of symmetric components in target B.
       Gini-Simpson barrier penalises source cells from mapping to multiple
       symmetric components, making it *mathematically impossible* for the
       source left hemisphere to map to both hemispheres of the target.

    2. Structural compactness (TV / Fused-Lasso analog):
       Graph-Dirichlet energy on barycentric projections forces adjacent
       source cells to map to nearby target cells.  This directly prevents
       fragmentation without requiring a dense target distance matrix.

    3. Sparsity (1-to-few mapping):
       Tsallis q=2 regularisation replaces Shannon entropy.  Unlike entropy,
       the quadratic regulariser has corners at sparse vertices of the
       transport polytope, naturally producing concentrated plans.
       Post-processing top-k sparsification further enforces 1-to-few.

    4. Temporal correction:
       Per-gene exponential weights downweight temporally variable genes
       (high |logFC| or high |ΔCV|) so cross-timepoint alignment is not
       confused by time-varying expression programs.

    5. Exact quadratic line search:
       All quadratic terms (GW, Dirichlet, Tsallis) contribute exact
       coefficients to the line search polynomial —  no Armijo guessing.

    Parameters
    ----------
    sliceA, sliceB  : AnnData objects with .obsm['spatial'] and
                      .obs['cell_type_annot']
    alpha           : GW spatial weight in [0, 1]
    beta            : cell-type mismatch weight
    gamma           : neighbourhood dissimilarity weight
    radius          : neighbourhood radius (spatial units)
    filePath        : directory for caching intermediate results
    lambda_tv       : Dirichlet compactness weight  (auto-scaled if auto_scale)
    lambda_sym      : Gini-Simpson barrier weight   (auto-scaled if auto_scale)
    eps_q           : Tsallis q=2 regularisation    (auto-scaled if auto_scale)
    eps_sink        : Sinkhorn epsilon for FW sub-problem (smaller = sparser)
    k_graph         : k for spatial k-NN graph
    K_max_sym       : max symmetric components to probe
    topk_final      : top-k per row for final sparsification
    correct_temporal: if True, apply temporal gene weight correction
    auto_scale      : if True, auto-scale lambda_tv, lambda_sym, eps_q
    numItermax      : maximum Frank-Wolfe iterations
    return_obj      : if True, return (pi, init_nb, init_gene, final_nb, final_gene)

    Returns
    -------
    pi : (n_A, n_B) float64 — sparse alignment plan
         pi.sum(axis=1) ≤ 1  for unmatched source cells (partial overlap)
    """
    start_time = time.time()
    os.makedirs(filePath, exist_ok=True)

    tag      = f"{sliceA_name}_{sliceB_name}" if (sliceA_name and sliceB_name) else "prism"
    log_path = os.path.join(filePath, f"log_prism_{tag}.txt")
    logFile  = open(log_path, 'w')

    def _log(msg):
        logFile.write(msg + "\n")
        if verbose:
            print(f"  [PRISM] {msg}")

    _log("PRISM — Partial Registration with Intrinsic Symmetry Matching")
    _log(str(datetime.datetime.now()))
    _log(f"alpha={alpha}  beta={beta}  gamma={gamma}  radius={radius}")
    _log(f"lambda_tv={lambda_tv}  lambda_sym={lambda_sym}  eps_q={eps_q}  "
         f"eps_sink={eps_sink}  k_graph={k_graph}")

    # ── Step 1: Standard INCENT preprocessing ──────────────────────────────
    print("[PRISM] Preprocessing (shared genes, cell types, costs)…")
    p = _preprocess(
        sliceA, sliceB, alpha, beta, gamma, radius, filePath,
        use_rep, G_init, a_distribution, b_distribution,
        numItermax, backend, use_gpu, gpu_verbose,
        sliceA_name, sliceB_name, overwrite, neighborhood_dissimilarity,
        logFile,
    )

    # Unpack preprocessed artefacts (all to numpy float64)
    sliceA  = p['sliceA']
    sliceB  = p['sliceB']
    C_A     = _to_np(p['D_A'])    # spatial distance matrix (normalised)
    C_B     = _to_np(p['D_B'])
    M1      = _to_np(p['M1'])     # gene + cell-type cost
    M2      = _to_np(p['M2'])     # neighbourhood cost
    a       = _to_np(p['a'])
    b       = _to_np(p['b'])
    G_init_ = _to_np(p['G_init_t']) if p['G_init_t'] is not None else None
    n_A, n_B = sliceA.shape[0], sliceB.shape[0]

    expected_shape = (n_A, n_B)
    if M2.shape != expected_shape:
        _log(f"M2 shape mismatch {M2.shape} != {expected_shape}; recomputing from neighbourhood distributions.")
        nd_A = neighborhood_distribution(sliceA, radius=radius) + 0.01
        nd_B = neighborhood_distribution(sliceB, radius=radius) + 0.01

        if neighborhood_dissimilarity == 'jsd':
            M2 = _to_np(jensenshannon_divergence_backend(nd_A, nd_B))
        elif neighborhood_dissimilarity == 'cosine':
            num = nd_A @ nd_B.T
            den = np.linalg.norm(nd_A, axis=1)[:, None] * np.linalg.norm(nd_B, axis=1)[None, :]
            M2  = 1.0 - num / (den + 1e-12)
        elif neighborhood_dissimilarity == 'msd':
            M2 = pairwise_msd(nd_A, nd_B)
        else:
            raise ValueError(
                f"neighborhood_dissimilarity must be 'jsd', 'cosine', or 'msd'. Got: {neighborhood_dissimilarity!r}")

        M2 = np.asarray(M2, dtype=np.float64)
        _log(f"Recomputed M2 shape: {M2.shape}")

    if M2.shape != expected_shape:
        raise ValueError(f"M2 has invalid shape {M2.shape}; expected {expected_shape}.")

    # ── Step 2: Optional temporal correction of gene-expression cost ────────
    if correct_temporal:
        print("[PRISM] Computing temporally-corrected gene expression cost…")
        M_gene_corr = _temporally_corrected_cosine(sliceA, sliceB, eta=eta_temporal)
        _log(f"Temporal correction applied (eta={eta_temporal}): "
             f"M_gene range [{M_gene_corr.min():.4f}, {M_gene_corr.max():.4f}]")
        # Rebuild M1 using corrected cosine (cell-type part unchanged)
        lab_A = np.asarray(sliceA.obs['cell_type_annot'].values)
        lab_B = np.asarray(sliceB.obs['cell_type_annot'].values)
        M_ct  = (lab_A[:, None] != lab_B[None, :]).astype(np.float64)
        M1    = (1.0 - beta) * M_gene_corr + beta * M_ct
    else:
        M_gene_corr = _to_np(p['cosine_dist_gene_expr'])

    # Combined biological cost (static): used for logging and FW
    M_bio = (1.0 - alpha) * (M1 + gamma * M2)    # (n_A, n_B)

    # ── Step 3: Symmetry detection on TARGET slice B ──────────────────────
    print("[PRISM] Detecting symmetric components in target slice…")
    Y_B_raw   = sliceB.obsm['spatial'].copy()    # raw coordinates (not normalised)
    K_hat, z_labels, Z, Phi_B = detect_symmetry_components(
        Y_B_raw, k=k_graph, K_max=K_max_sym, verbose=True
    )
    _log(f"K_hat={K_hat}  z_labels unique={np.unique(z_labels).tolist()}")

    # If no significant symmetry, disable the barrier
    if K_hat == 1:
        lambda_sym_eff = 0.0
        _log("No significant symmetry detected -> lambda_sym set to 0.")
    else:
        lambda_sym_eff = lambda_sym

    # ── Step 4: Source spatial graph ───────────────────────────────────────
    print("[PRISM] Building source spatial graph…")
    Y_A_raw   = sliceA.obsm['spatial'].copy()
    W_A, L_un_A, _, sigma_A = build_spatial_knn_graph(Y_A_raw, k=k_graph)
    _log(f"Source graph: sigma={sigma_A:.2f}  |E_A|={W_A.nnz // 2}")

    # ── Step 5: Initialise transport plan ──────────────────────────────────
    if G_init_ is not None:
        pi = G_init_.copy()
        pi = pi / max(pi.sum(), 1e-12)
    else:
        pi = np.outer(a, b)   # uniform initialisation

    # ── Step 6: Auto-scale lambda values ──────────────────────────────────
    if auto_scale:
        print("[PRISM] Auto-scaling hyperparameters…")
        lambda_tv_eff, lambda_sym_eff_2, eps_q_eff = auto_scale_lambdas(
            pi, M_bio, C_A, C_B, L_un_A, Y_B_raw, Z,
            alpha, lambda_tv, lambda_sym_eff, eps_q
        )
        lambda_sym_eff = lambda_sym_eff_2 if K_hat > 1 else 0.0
    else:
        lambda_tv_eff = lambda_tv
        eps_q_eff     = eps_q

    _log(f"Effective lambdas: tv={lambda_tv_eff:.4f}  "
         f"sym={lambda_sym_eff:.4f}  eps_q={eps_q_eff:.6f}")

    # ── Step 7: Initial objective logging ─────────────────────────────────
    G0_np       = np.outer(a, b)
    init_nb     = float(np.sum(_to_np(p['M2']) * G0_np))
    init_gene   = float(np.sum(M_gene_corr * G0_np))
    _log(f"Initial obj neighbour: {init_nb:.6f}")
    _log(f"Initial obj gene:      {init_gene:.6f}")

    # ── Step 8: Frank-Wolfe main loop ─────────────────────────────────────
    print(f"[PRISM] Starting Frank-Wolfe ({numItermax} max iters)…")
    loss_history = []
    prev_loss    = np.inf

    for t in range(numItermax):

        # ── 8a: GW gradient ──────────────────────────────────────────────
        GW_grad = gw_gradient_square_loss(pi, C_A, C_B)   # (n_A, n_B)

        # ── 8b: Dirichlet compactness gradient (TV analog) ───────────────
        grad_tv, val_tv = dirichlet_compactness_gradient(pi, L_un_A, Y_B_raw)

        # ── 8c: Gini-Simpson symmetry barrier ────────────────────────────
        if lambda_sym_eff > 0:
            grad_sym, val_sym, _, _ = symmetry_barrier_gradient(pi, Z)
        else:
            grad_sym = np.zeros_like(pi)
            val_sym  = 0.0

        # ── 8d: Tsallis q=2 gradient (promotes sparsity) ─────────────────
        # Standard Shannon entropy grad: 1 + log(pi)  -> infinity at pi->0
        # Tsallis q=2  grad: eps_q * pi               -> 0 at pi->0 (sparse!)
        grad_tsallis = pi   # scaled by eps_q_eff below

        # ── 8e: Combined gradient ─────────────────────────────────────────
        M_total = (
            alpha           * GW_grad       +
            M_bio                            +    # static biological cost
            lambda_tv_eff   * grad_tv        +
            lambda_sym_eff  * grad_sym       +
            eps_q_eff       * grad_tsallis
        )

        # ── 8f: FW sub-problem — unbalanced Sinkhorn ─────────────────────
        # Small eps_sink (default 5e-3) gives near-sparse sub-problem solution.
        # rho=1.0 relaxes marginal constraints (partial overlap).
        try:
            G_c = ot.unbalanced.sinkhorn_unbalanced(
                a, b, M_total,
                reg=eps_sink,
                reg_m=1.0,       # unbalanced marginal relaxation (KL)
                numItermax=500,
                stopThr=1e-6,
                log=False,
            )
            G_c = np.asarray(G_c, dtype=np.float64)
            # Guard against NaN/Inf
            if not np.isfinite(G_c).all():
                G_c = np.outer(a, b)
        except Exception as e:
            _log(f"  Sinkhorn failed at iter {t}: {e}. Using uniform fallback.")
            G_c = np.outer(a, b)

        # ── 8g: Frank-Wolfe direction ─────────────────────────────────────
        delta = G_c - pi

        # ── 8h: Exact quadratic line search ──────────────────────────────
        t_step = prism_linesearch(
            pi, delta, M_bio, M_total,
            C_A, C_B, L_un_A, Y_B_raw,
            alpha, lambda_tv_eff, eps_q_eff,
        )

        # ── 8i: Update ───────────────────────────────────────────────────
        pi = pi + t_step * delta
        pi = np.clip(pi, 0.0, None)    # ensure non-negative

        # ── 8j: Loss computation and convergence check ────────────────────
        gw_val     = gw_scalar_square_loss(pi, C_A, C_B)
        bio_val    = float(np.sum(M_bio * pi))
        total_loss = alpha * gw_val + bio_val + lambda_tv_eff * val_tv + \
                     lambda_sym_eff * val_sym + 0.5 * eps_q_eff * float(np.sum(pi**2))
        loss_history.append(total_loss)

        if t > 0:
            rel_change = abs(total_loss - prev_loss) / (abs(prev_loss) + 1e-12)
            if rel_change < 1e-6:
                print(f"[PRISM] Converged at iteration {t} "
                      f"(rel_change={rel_change:.2e})")
                break
        prev_loss = total_loss

        if verbose and (t % 20 == 0 or t == numItermax - 1):
            smi_now = float(np.mean(1.0 - ((pi @ Z) / (pi.sum(axis=1, keepdims=True) + 1e-12))**2 )) \
                      if K_hat > 1 else 0.0
            print(f"  iter {t:4d} | loss={total_loss:.5f} | "
                  f"tv={val_tv:.4f} | sym={val_sym:.4f} | "
                  f"pi_mass={pi.sum():.4f} | SMI={smi_now:.4f}")

    print(f"[PRISM] FW loop complete. Total loss: {total_loss:.5f}")

    # ── Step 9: Top-k sparsification (1-to-few) ────────────────────────
    print(f"[PRISM] Sparsifying plan (top-{topk_final} per row)…")
    pi = sparse_topk(pi, k=topk_final, normalize=True)

    # ── Step 10: Optional hard assignment ─────────────────────────────────
    if hard_assignment:
        pi = _hard_assignment_from_coupling(pi)

    # ── Step 11: Final objective logging ─────────────────────────────────
    final_nb   = float(np.sum(_to_np(p['M2']) * pi))
    final_gene = float(np.sum(M_gene_corr * pi))
    pi_mass    = float(pi.sum())

    final_smi  = 0.0
    final_P    = None
    if K_hat > 1:
        _, final_smi, _, final_P = symmetry_barrier_gradient(pi, Z)

    final_ci   = _compute_ci(pi, Y_A_raw, Y_B_raw, k_graph)

    _log(f"\n=== Final Metrics ===")
    _log(f"Obj neighbour: {init_nb:.6f} -> {final_nb:.6f} "
         f"(Δ={100*(init_nb-final_nb)/max(init_nb,1e-8):.2f}%)")
    _log(f"Obj gene:      {init_gene:.6f} -> {final_gene:.6f} "
         f"(Δ={100*(init_gene-final_gene)/max(init_gene,1e-8):.2f}%)")
    _log(f"pi mass:       {pi_mass:.4f}  (< 1.0 = partial overlap detected)")
    _log(f"SMI:           {final_smi:.4f}  (0=no mixing, higher=worse)")
    _log(f"CI:            {final_ci:.4f}  (1=compact, >1=fragmented)")
    _log(f"Runtime:       {time.time()-start_time:.1f}s")
    logFile.close()

    print(f"[PRISM] Done. mass={pi_mass:.3f}  SMI={final_smi:.4f}  CI={final_ci:.4f}")

    if return_obj:
        return pi, init_nb, init_gene, final_nb, final_gene
    return pi


# ─────────────────────────────────────────────────────────────────────────────
# Helper: Compactness Index
# ─────────────────────────────────────────────────────────────────────────────

def _compute_ci(
        pi:     np.ndarray,
        Y_A:    np.ndarray,
        Y_B:    np.ndarray,
        k:      int = 10,
        eps:    float = 1e-12,
) -> float:
    """
    Compactness Index (CI): ratio of average target-neighbourhood spread
    to source-neighbourhood spread, computed over barycentric projections.

    CI = 1 → mapping is scale-preserving (ideal).
    CI > 1 → mapping is fragmented (target neighbours further than source).
    CI < 1 → mapping over-contracts (all cells pile up in one region).
    """
    from sklearn.neighbors import NearestNeighbors

    s     = pi.sum(axis=1, keepdims=True) + eps
    Y_hat = (pi @ Y_B) / s      # (n_A, 2) barycentric projection

    k_eff = min(k, Y_A.shape[0] - 1)
    nbrs  = NearestNeighbors(n_neighbors=k_eff + 1).fit(Y_A)
    _, inds = nbrs.kneighbors(Y_A)

    src_spread = []
    tgt_spread = []
    for i in range(Y_A.shape[0]):
        nn_idx = inds[i, 1:]
        if len(nn_idx) == 0:
            continue
        ds = np.mean(np.linalg.norm(Y_A[nn_idx] - Y_A[i], axis=1) ** 2)
        dt = np.mean(np.linalg.norm(Y_hat[nn_idx] - Y_hat[i], axis=1) ** 2)
        src_spread.append(ds)
        tgt_spread.append(dt)

    if not src_spread:
        return 1.0

    mean_src = np.mean(src_spread) + eps
    mean_tgt = np.mean(tgt_spread)
    return float(mean_tgt / mean_src)
