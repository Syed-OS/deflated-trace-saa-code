"""Phase 4.3: numerical check of the fast-rate results (Section 5 of the SAA paper).

Checks, on three instance families, every quantity in those results:

* Lemma F1 (exact expansions), on random small instances with deflation (k >= 0), with
  Q both random and truncated SVD, and arbitrary reference points:
    Phi(w) - Phi(w') = -sum_i dw_i ||M(w')^{-1} a_i||^2 + tr X,
    e(w) - e(w')     =  sum_i dw_i c_i^T E c_i - tr(E P_perp X P_perp),
  with X = M'^{-1} dH M^{-1} dH M'^{-1}, c_i = P_perp M'^{-1} a_i, and the remainder
  representation tr(E P X P) = sum_jl V_jl c_j^T E c_l, V = dW G(w) dW. Also the two
  remainder bounds |R| <= theta_V tr X and |R| <= q_c (sum_j |dw_j| sqrt(G_jj) ||c_j||)^2,
  the range statement range(P X P) in span{b_i}, nu_* <= D*/s at the optimum, the identity
  Phi(w) - Phi* = <gamma, w> + tr X, and the certified quadratic-growth constant mu_2.
* Theorem F (fast rate under quadratic growth) and its corollaries, and Theorem F-sharp
  (the classical constant under strict complementarity), on
    - block:  the tied block instance of Parts I-II (p in {50, 200}, s rho in {1, 10});
    - sphere: the Step 4.3 family of p43_rates (p = 200, n = 40, s rho in {1, 10});
    - decay:  p = 120, n = 60, singular values j^{-1/2}, deflation k in {0, 5, 20} by
              truncated SVD (tests the deflation-aware constant tau_k).
  For every (instance, N, seed): the SAA minimizer w_hat (sequential QP, relative
  Frank--Wolfe gap 1e-12), the exact excess Delta, all random quantities of the theorems
  (g, theta_V, q_c, G, eta, zeta), every deterministic inequality in the proofs, and every
  bound; then ratios bound/Delta.

Outputs: results/p43_fastrate.{json,npz}, figures/p43_fastrate.pdf,
theory/generated/p43_fastrate.tex.
Run:  .venv/bin/python experiments/p43_fastrate.py [--figure-only]   (about 20 minutes on 4 cores)
Figures and macros only, from saved results:  ... p43_fastrate.py --figure-only
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import zlib  # noqa: E402
import math  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import p3_common as C_  # noqa: E402
from dtoed import optimizers as opt  # noqa: E402
from dtoed import reduced as rd  # noqa: E402
from dtoed import repro  # noqa: E402

NS = [10**2, 10**3, 10**4, 10**5, 10**6, 10**7]
NMAX = {"block": 10**6, "sphere": 10**7, "decay": 10**7}   # block: p x p probe Gram, p = 200
DELTA = 0.05
SOLVER_TOL = 1e-12


# ---------------------------------------------------------------------------
# instances: (name, A (n x p), Q (n x k), s)
# ---------------------------------------------------------------------------
def inst_block(p: int, x: float):
    """Tied block instance: orthonormal pairs (e_{2b-1} +- e_{2b})/sqrt 2, rho = 1, s = x."""
    A = np.zeros((p, p))
    for b in range(p // 2):
        A[2 * b, 2 * b] = A[2 * b + 1, 2 * b] = 1 / math.sqrt(2)
        A[2 * b, 2 * b + 1] = 1 / math.sqrt(2)
        A[2 * b + 1, 2 * b + 1] = -1 / math.sqrt(2)
    return A, np.zeros((p, 0)), x


def inst_sphere(srho: float, p: int = 200, n: int = 40):
    """The Step 4.3 family (same directions as p43_rates: seed 43), s = 1."""
    rng = np.random.default_rng(43)
    U = rng.standard_normal((p, n))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return math.sqrt(srho) * U.T, np.zeros((n, 0)), 1.0


def inst_decay(k: int, p: int = 120, n: int = 60, srho0: float = 10.0):
    """Ft = U diag(j^{-1/2}) V^T (Haar U, V), scaled so that s rho_0 = 10; Q = top-k SVD."""
    rng = np.random.default_rng(4303)
    Uh = np.linalg.qr(rng.standard_normal((p, n)))[0]
    Vh = np.linalg.qr(rng.standard_normal((n, n)))[0]
    Ft = (Uh * np.arange(1, n + 1) ** -0.5) @ Vh.T
    Ft *= math.sqrt(srho0 / np.einsum("ij,ij->i", Ft, Ft).max())
    A = Ft.T
    Q = np.linalg.svd(A)[0][:, :k]
    return A, Q, 1.0


def make(spec):
    kind, par = spec
    if kind == "block":
        return inst_block(*par)
    if kind == "sphere":
        return inst_sphere(par)
    return inst_decay(par)


SPECS = ([("block", (50, 1.0)), ("block", (50, 10.0)), ("block", (200, 1.0)),
          ("block", (200, 10.0))]
         + [("sphere", 1.0), ("sphere", 10.0)]
         + [("decay", 0), ("decay", 5), ("decay", 20)])
SEEDS = {"block": 20, "sphere": 10, "decay": 10}


def label(spec) -> str:
    kind, par = spec
    if kind == "block":
        return f"block p={par[0]} x={par[1]:g}"
    if kind == "sphere":
        return f"sphere srho={par:g}"
    return f"decay k={par}"


# ---------------------------------------------------------------------------
# deterministic quantities at the optimum
# ---------------------------------------------------------------------------
def precompute(A, Q, s):
    n, p = A.shape
    red = rd.Reduced.from_Ft(A.T)
    exact = opt.TraceInv(red.L, const=float(red.n - red.r))
    ref = opt.minimize_simplex(exact, p, s, tol=1e-14, maxit=500)
    ws = ref.w
    Pp = np.eye(n) - Q @ Q.T
    Hs = (A * ws) @ A.T
    Ms = np.eye(n) + Hs
    Msi = np.linalg.inv(Ms)
    U = Msi @ A                                    # u_i
    Cm = Pp @ U                                    # c_i
    tau = np.einsum("ij,ij->j", Cm, Cm)
    nu = np.einsum("ij,ij->j", U, U)
    nu_star = float(nu.max())
    gamma = nu_star - nu
    S = np.flatnonzero(ws > 1e-9 * s / p)
    off = np.setdiff1d(np.arange(p), S)
    gamma_min = float(gamma[off].min()) if off.size else math.inf
    Gs = A.T @ Msi @ A                             # G*_ij = a_i^T M*^{-1} a_j
    Gam = U.T @ U                                  # u_i^T u_j
    Hess = 2.0 * Gs * Gam                          # Hessian of Phi_A at w*
    # face: v supported on S, 1^T v = 0
    ones = np.ones((S.size, 1)) / math.sqrt(S.size)
    BF = np.linalg.svd(np.eye(S.size) - ones @ ones.T)[0][:, : S.size - 1]
    HF = BF.T @ Hess[np.ix_(S, S)] @ BF
    HFinv = np.linalg.inv(HF)
    Sig = 2.0 * ((Cm.T @ Cm) ** 2 - (Cm**2).T @ (Cm**2))   # N Cov of grad e at w*
    C_face = float(0.5 * np.trace(HFinv @ (BF.T @ Sig[np.ix_(S, S)] @ BF)))
    # V = span{b_i}
    B = Pp @ A
    Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
    BV = Ub[:, sb > 1e-10 * sb.max()]
    # certified quadratic growth (Proposition F5(b))
    K = A.T @ A
    ones_p = np.ones((p, 1)) / math.sqrt(p)
    B0 = np.linalg.svd(np.eye(p) - ones_p @ ones_p.T)[0][:, : p - 1]     # basis of 1-perp
    lam_plus = float(np.linalg.eigvalsh(B0.T @ (Gam * K) @ B0)[0])         # Gamma_* o K
    lam_KK = float(np.linalg.eigvalsh(B0.T @ (K * K) @ B0)[0])
    a2 = np.einsum("ij,ij->j", A, A)
    rho0 = float(a2.max())
    Hs_norm = float(np.linalg.eigvalsh(Hs).max())
    mu2 = 2 * lam_plus / (1 + s * rho0)
    H0 = B0.T @ Hess @ B0                                                  # Hessian on 1-perp
    lam_H = float(np.linalg.eigvalsh(H0)[0])
    H0inv = np.linalg.inv(H0)
    C_full = float(0.5 * np.trace(H0inv @ (B0.T @ Sig @ B0)))
    b2 = np.einsum("ij,ij->j", B, B)
    D = float(n - ref.f)
    return dict(red=red, exact=exact, ws=ws, phistar=float(ref.f), ref_gap=float(ref.gap),
                B0=B0, H0inv=H0inv, lam_H=lam_H, C_full=C_full, lam_KK=lam_KK,
                Pp=Pp, Ms=Ms, Msi=Msi, U=U, Cm=Cm, tau=tau, nu_star=nu_star, gamma=gamma,
                S=S, off=off, gamma_min=gamma_min, Gs=Gs, Hess=Hess, BF=BF, HFinv=HFinv,
                C_face=C_face, BV=BV, dimV=int(BV.shape[1]), lam_plus=lam_plus, mu2=mu2,
                mu1=mu2 / p, rho0=rho0, Hs_norm=Hs_norm, kappa=float((a2 * tau).max()),
                Hmax=float(np.diag(Hess).max()), rho_k=float(b2.max()), Dstar=D,
                Msqi=np.linalg.inv(np.linalg.cholesky(Ms)), pi=ws / s, s=s, n=n, p=p, A=A, B=B)


def probe_gram(rng, n: int, N: int, chunk: int = 50_000) -> np.ndarray:
    S = np.zeros((n, n))
    done = 0
    while done < N:
        c = min(chunk, N - done)
        Z = rng.integers(0, 2, size=(n, c)).astype(float) * 2.0 - 1.0
        S += Z @ Z.T
        done += c
    return S / N


def draw(pre, N: int, seed_seq) -> dict:
    A, s, n, p = pre["A"], pre["s"], pre["n"], pre["p"]
    rng = np.random.default_rng(seed_seq)
    SN = probe_gram(rng, n, N)
    E = SN - np.eye(n)
    Pp = pre["Pp"]
    Vt = (np.eye(n) - Pp) + Pp @ SN @ Pp             # deflated probe matrix
    red = pre["red"]
    Vr = red.V.T @ Vt @ red.V
    saa = opt.TraceInv(red.L, V=Vr, const=float(n - np.trace(Vr)))
    res = opt.minimize_simplex(saa, p, s, w0=pre["ws"], tol=SOLVER_TOL, maxit=500)
    wh = res.w
    ws = pre["ws"]
    dw = wh - ws
    exact = pre["exact"]
    Delta = float(exact.value(wh) - pre["phistar"])
    # e = Phi - Phi_hat
    e_h = exact.value(wh) - saa.value(wh)
    e_s = pre["phistar"] - saa.value(ws)
    saa_gap = float(res.gap)                         # Phi_hat(w_hat) - min Phi_hat <= gap
    Cm = pre["Cm"]
    CEC = Cm.T @ E @ Cm
    g = np.diag(CEC).copy()
    g_inf = float((g.max() - g.min()) / 2)
    g_2 = float(np.linalg.norm(g - g.mean()))
    nzt = pre["tau"] > 1e-14 * pre["tau"].max()
    q_c = float(np.abs(CEC[np.ix_(nzt, nzt)]
                       / np.sqrt(np.outer(pre["tau"][nzt], pre["tau"][nzt]))).max())
    BV = pre["BV"]
    theta = float(np.abs(np.linalg.eigvalsh(BV.T @ E @ BV)).max())
    # remainder and X
    Hh = (A * wh) @ A.T
    Mh = np.eye(n) + Hh
    Mhi = np.linalg.inv(Mh)
    dH = (A * dw) @ A.T
    X = pre["Msi"] @ dH @ Mhi @ dH @ pre["Msi"]
    trX = float(np.trace(X))
    R = float(np.trace(E @ Pp @ X @ Pp))
    Xp = Mhi @ dH @ pre["Msi"] @ dH @ Mhi
    trXp = float(np.trace(Xp))
    Rp = float(np.trace(E @ Pp @ Xp @ Pp))
    gamma = pre["gamma"]
    d1 = float(np.abs(dw).sum())
    d2 = float(np.linalg.norm(dw))
    # face quantities for Theorem F-sharp
    S_, off = pre["S"], pre["off"]
    nu_c = float(g @ pre["pi"])
    gF = pre["BF"].T @ (g[S_] - nu_c)
    G2 = float(gF @ pre["HFinv"] @ gF)
    eta = float(((g[off] - nu_c).clip(min=0) / gamma[off]).max()) if off.size else 0.0
    Kz = pre["Msqi"] @ dH @ pre["Msqi"].T
    zeta = float(np.abs(np.linalg.eigvalsh(Kz)).max())
    zeta_bd = float(np.diag(pre["Gs"]).max() * d1)
    # b-pair distortion for the slow certificate (Corollary A-excess of v1)
    B = pre["B"]
    bb = np.einsum("ij,ij->j", B, B)
    nzb = bb > 1e-14 * bb.max()
    BEB = B[:, nzb].T @ E @ B[:, nzb]
    qt_b = float(np.abs(BEB / np.sqrt(np.outer(bb[nzb], bb[nzb]))).max())
    mu1, mu2 = pre["mu1"], pre["mu2"]
    mu2loc = 2 * pre["lam_plus"] / (1 + np.linalg.eigvalsh(Hh).max())
    inf = math.inf
    out = dict(
        N=N, Delta=Delta, saa_gap=saa_gap, converged=bool(res.converged),
        support=int(np.sum(wh > 1e-9 * s / p)), d1=d1, d2=d2,
        g_inf=g_inf, g_2=g_2, q_c=q_c, theta=theta, trX=trX, R=R, trXp=trXp, Rp=Rp,
        G2=G2, eta=eta, zeta=zeta, zeta_bd=zeta_bd, qt_b=qt_b, mu2loc=float(mu2loc),
        # checks (should be <= 0 up to rounding / solver slack)
        chk_basic=Delta - (e_h - e_s) - saa_gap,
        chk_ident=abs((e_h - e_s) - (float(g @ dw) - R)) / max(1e-300, abs(e_h - e_s) + 1e-16),
        chk_split=abs(Delta - (float(gamma @ wh) + trX)) / max(Delta, 1e-16),
        chk_R=abs(R) - theta * trX,
        chk_Rp=abs(Rp) - theta * trXp,
        chk_chain_V=Delta - (g_inf * d1 + theta * Delta) - saa_gap,
        chk_chain_c=Delta - (g_inf * d1 + q_c * pre["kappa"] * d1**2) - saa_gap,
        chk_qg=0.5 * mu2 * d2**2 - Delta,
        chk_qgloc=0.5 * mu2loc * d2**2 - Delta,
        chk_zeta=zeta - zeta_bd,
    )
    # bounds
    out["F_l1"] = 2 * g_inf**2 / (mu1 * (1 - theta) ** 2) if theta < 1 else inf
    th_c = 2 * q_c * pre["kappa"] / mu1
    out["theta_c"] = th_c
    out["F_l1_df"] = 2 * g_inf**2 / (mu1 * (1 - th_c) ** 2) if th_c < 1 else inf
    out["F_l2"] = 2 * g_2**2 / (mu2 * (1 - theta) ** 2) if theta < 1 else inf
    out["F_l2_loc"] = 2 * g_2**2 / (mu2loc * (1 - theta) ** 2) if theta < 1 else inf
    # Theorem F uses quadratic growth only at w_hat: the realized constants 2 Delta / dist^2
    # isolate the slack of the argument from the slack of the certified mu.
    if Delta > 0 and d2 > 0:
        mu1e, mu2e = 2 * Delta / d1**2, 2 * Delta / d2**2
        out["F_l1_emp"] = 2 * g_inf**2 / (mu1e * (1 - theta) ** 2) if theta < 1 else inf
        out["F_l2_emp"] = 2 * g_2**2 / (mu2e * (1 - theta) ** 2) if theta < 1 else inf
    else:
        out["F_l1_emp"] = out["F_l2_emp"] = 0.0
    # Hessian-norm form (local curvature, no strict complementarity): Corollary F4(c)
    g0 = pre["B0"].T @ g
    G2full = float(g0 @ pre["H0inv"] @ g0)
    out["G2full"] = G2full
    qH = 0.5 * float(dw @ pre["Hess"] @ dw)
    out["chk_localqg"] = (qH / (1 + zeta) - trX) / max(qH, 1e-300)        # Lemma F1(f)
    out["chk_localqg2"] = (qH / (1 + zeta) ** 2 - trXp) / max(qH, 1e-300)
    if theta < 1:
        out["F_hess"] = 2 * (1 + zeta) * G2full / (1 - theta) ** 2
        # a priori zeta: ||dw||_1 <= sqrt(p) ||dw||_2 <= sqrt(p) 2 g_2 / (mu2 (1 - theta))
        zb2 = float(np.diag(pre["Gs"]).max() * math.sqrt(p) * 2 * g_2 / (mu2 * (1 - theta)))
        out["F_hess_apriori"] = 2 * (1 + zb2) * G2full / (1 - theta) ** 2
    else:
        out["F_hess"] = out["F_hess_apriori"] = inf
    G = math.sqrt(G2)
    den = 1 - theta - eta - (2 * G * math.sqrt(pre["Hmax"]) / pre["gamma_min"]
                             if off.size else 0.0)
    out["den_sharp"] = den
    # lower bound (Theorem F5(b)): oracle design w_o = w_* + t d, d = H_F^{-1} g_F / G
    out["F_sharp_lo"] = 0.0
    out["oracle_feasible"] = False
    if theta < 1 and den > 0 and G > 0:
        d = np.zeros(p)
        d[S_] = pre["BF"] @ (pre["HFinv"] @ gF) / G
        zo = G * float(np.abs(d) @ np.diag(pre["Gs"]))          # zeta at w_o, for t <= G
        feas = G * float(np.max(np.abs(d[S_]) / ws[S_])) <= 1.0
        out["oracle_feasible"] = bool(feas)
        if feas and zo < 1:
            a = (1 - zo) / (1 + theta)
            disc = max(1 + zeta - a * den, 0.0)
            u_lo = (math.sqrt(1 + zeta) - math.sqrt(disc)) / den
            out["F_sharp_lo"] = 0.5 * G2 * u_lo**2
    if theta < 1 and den > 0:
        out["F_sharp"] = (1 + zeta) ** 2 * G2 / (2 * (1 - theta) * den)
        # a priori zeta: zeta <= max G*_ii * ||dw||_1 and ||dw||_1 <= 2 g_inf / (mu1 (1-theta))
        zb = float(np.diag(pre["Gs"]).max() * 2 * g_inf / (mu1 * (1 - theta)))
        out["F_sharp_apriori"] = (1 + zb) ** 2 * G2 / (2 * (1 - theta) * den)
    else:
        out["F_sharp"] = out["F_sharp_apriori"] = inf
    m = min(math.sqrt(pre["Dstar"]), pre["Dstar"])
    out["slow"] = 2 * s * pre["rho_k"] * (1 + m) * qt_b
    out["half_G2"] = 0.5 * G2
    return out


def run(spec) -> dict:
    A, Q, s = make(spec)
    pre = precompute(A, Q, s)
    kind = spec[0]
    tag = zlib.crc32(label(spec).encode())
    rows = []
    for N in [N for N in NS if N <= NMAX[kind]]:
        for sd in range(SEEDS[kind]):
            rows.append(draw(pre, N, [4303, tag, N, sd]))
    info = {k: pre[k] for k in ("phistar", "ref_gap", "nu_star", "gamma_min", "C_face", "dimV",
                                "C_full", "lam_H", "lam_KK",
                                "lam_plus", "mu2", "mu1", "rho0", "Hs_norm", "kappa", "Hmax",
                                "rho_k", "Dstar", "s", "n", "p")}
    info["tau_max"] = float(pre["tau"].max())
    info["support"] = int(pre["S"].size)
    info["Q_k"] = int(Q.shape[1])
    info["nu_over_Dstar_s"] = pre["nu_star"] * s / pre["Dstar"]
    print(label(spec), {k: info[k] for k in ("C_face", "mu1", "gamma_min", "dimV", "tau_max",
                                             "support")}, flush=True)
    return {"spec": list(spec), "label": label(spec), "info": info, "rows": rows}


# ---------------------------------------------------------------------------
# Lemma F1 on random small instances
# ---------------------------------------------------------------------------
def check_identities(trials: int = 600) -> dict:
    rng = np.random.default_rng(43031)
    worst: dict = {}

    def upd(k, v):
        worst[k] = max(worst.get(k, -math.inf), float(v))

    cnt = 0
    for _ in range(trials):
        n = int(rng.integers(4, 14))
        p = int(rng.integers(3, 18))
        k = int(rng.integers(0, min(4, n - 1)))
        A = rng.standard_normal((n, p)) * rng.uniform(0.2, 3, size=p)
        if k and rng.random() < 0.5:
            Q = np.linalg.svd(A)[0][:, :k]
        elif k:
            Q = np.linalg.qr(rng.standard_normal((n, k)))[0]
        else:
            Q = np.zeros((n, 0))
        s = 10 ** rng.uniform(-1.5, 1.5)
        N = int(rng.integers(1, 80))
        Z = rng.choice([-1.0, 1.0], size=(n, N))
        E = Z @ Z.T / N - np.eye(n)
        w = rng.dirichlet(np.ones(p) * rng.uniform(0.2, 2)) * s
        w2 = rng.dirichlet(np.ones(p) * rng.uniform(0.2, 2)) * s
        Pp = np.eye(n) - Q @ Q.T
        M1, M2 = np.eye(n) + (A * w) @ A.T, np.eye(n) + (A * w2) @ A.T
        M1i, M2i = np.linalg.inv(M1), np.linalg.inv(M2)
        U2 = M2i @ A
        C2 = Pp @ U2
        if np.linalg.norm(C2) < 1e-6 * np.linalg.norm(A):
            continue                                   # deflation removes everything
        cnt += 1
        dw = w - w2
        dH = (A * dw) @ A.T
        X = M2i @ dH @ M1i @ dH @ M2i
        lhs = np.trace(M1i) - np.trace(M2i)
        upd("phi", abs(lhs - (-dw @ np.einsum("ij,ij->j", U2, U2) + np.trace(X))) / max(1, abs(lhs)))
        e1 = np.trace(E @ Pp @ (np.eye(n) - M1i) @ Pp)
        e2 = np.trace(E @ Pp @ (np.eye(n) - M2i) @ Pp)
        CEC = C2.T @ E @ C2
        R = np.trace(E @ Pp @ X @ Pp)
        upd("e", abs((e1 - e2) - (dw @ np.diag(CEC) - R)) / max(1, abs(e1 - e2)))
        G1 = A.T @ M1i @ A
        Vm = dw[:, None] * G1 * dw[None, :]
        upd("R_repr", abs(R - np.sum(Vm * CEC)) / max(1e-300, np.abs(Vm).sum() * np.abs(CEC).max()))
        B = Pp @ A
        Ub, sb, _ = np.linalg.svd(B, full_matrices=False)
        BV = Ub[:, sb > 1e-10 * sb.max()]
        th = np.abs(np.linalg.eigvalsh(BV.T @ E @ BV)).max()
        upd("R_over_thetaX", abs(R) / (th * np.trace(X)))
        tau = np.einsum("ij,ij->j", C2, C2)
        nz = tau > 1e-14 * tau.max()
        qc = np.abs(CEC[np.ix_(nz, nz)] / np.sqrt(np.outer(tau[nz], tau[nz]))).max()
        bd = qc * (np.abs(dw) * np.sqrt(np.diag(G1)) * np.sqrt(tau)).sum() ** 2
        upd("R_over_qc", abs(R) / bd)
        upd("Gjj_over_a2", (np.diag(G1) / np.einsum("ij,ij->j", A, A)).max())
        Y = Pp @ X @ Pp
        upd("range", np.linalg.norm(Y - BV @ (BV.T @ Y @ BV) @ BV.T) / np.linalg.norm(Y))
    worst["count"] = cnt
    # optimum-based: identity (a), nu_* <= D*/s, certified quadratic growth
    rng = np.random.default_rng(43032)
    for _ in range(60):
        n = int(rng.integers(5, 15))
        p = int(rng.integers(5, 30))
        A = rng.standard_normal((n, p)) * rng.uniform(0.2, 3, size=p)
        s = 10 ** rng.uniform(-1, 1.5)
        pre = precompute(A, np.zeros((n, 0)), s)
        ws = pre["ws"]
        for _ in range(20):
            w = rng.dirichlet(np.ones(p) * rng.uniform(0.2, 2)) * s
            M = np.eye(n) + (A * w) @ A.T
            dH = (A * (w - ws)) @ A.T
            X = pre["Msi"] @ dH @ np.linalg.inv(M) @ dH @ pre["Msi"]
            lhs = np.trace(np.linalg.inv(M)) - pre["phistar"]
            upd("split", abs(lhs - (pre["gamma"] @ w + np.trace(X))) / max(1e-12, lhs))
            dw_ = w - ws
            Kz = pre["Msqi"] @ dH @ pre["Msqi"].T
            zeta = np.abs(np.linalg.eigvalsh(Kz)).max()
            upd("zeta_bd", zeta / (np.abs(dw_) @ np.diag(pre["Gs"])))
            qH = 0.5 * dw_ @ pre["Hess"] @ dw_
            Mi = np.linalg.inv(M)
            Xp = Mi @ dH @ pre["Msi"] @ dH @ Mi
            upd("curv_X", (qH / (1 + zeta)) / np.trace(X))
            upd("curv_Xp", (qH / (1 + zeta) ** 2) / np.trace(Xp))
            # Hessian formula of Phi_A (finite differences along dw_)
            h = 1e-4
            f = lambda t: np.trace(np.linalg.inv(np.eye(n) + (A * (ws + t * dw_)) @ A.T))
            fd2 = (f(h) - 2 * f(0) + f(-h)) / h**2
            upd("hess_fd", abs(fd2 - 2 * qH) / max(1e-12, abs(2 * qH)))
            upd("qg_cert", 0.5 * pre["mu2"] * np.sum((w - ws) ** 2) / lhs)
        upd("nu_over_Dstar_s", pre["nu_star"] * s / pre["Dstar"])
        upd("support_gamma", float(pre["gamma"] @ ws) / s)
        upd("ref_gap", pre["ref_gap"])
    return worst


# ---------------------------------------------------------------------------
# summaries, figure, macros
# ---------------------------------------------------------------------------
def summarize(res, ident) -> dict:
    allrows = [r for x in res for r in x["rows"]]
    chk = {k: max(r[k] for r in allrows)
           for k in ("chk_basic", "chk_split", "chk_R", "chk_Rp", "chk_chain_V", "chk_chain_c",
                     "chk_qg", "chk_qgloc", "chk_zeta", "chk_localqg", "chk_localqg2")}
    chk["chk_ident"] = max(r["chk_ident"] for r in allrows if r["Delta"] > 1e-10)
    viol = {}
    for b in ("F_l1", "F_l1_df", "F_l2", "F_l2_loc", "F_l1_emp", "F_l2_emp", "F_hess",
              "F_hess_apriori", "F_sharp", "F_sharp_apriori", "slow"):
        viol[b] = max((r["Delta"] - r[b] - r["saa_gap"]) for r in allrows)
    viol["F_sharp_lo"] = max((r["F_sharp_lo"] - r["Delta"] - r["saa_gap"]) for r in allrows)
    per = {}
    for x in res:
        lab = x["label"]
        tab = []
        for N in sorted({r["N"] for r in x["rows"]}):
            rr = [r for r in x["rows"] if r["N"] == N]
            D = np.array([r["Delta"] for r in rr])
            ent = {"N": N, "mean": float(D.mean()), "median": float(np.median(D)),
                   "NmeanOverC": float(N * D.mean() / x["info"]["C_face"]),
                   "conv": int(sum(r["converged"] for r in rr))}
            for b in ("F_l1", "F_l1_df", "F_l2", "F_l2_loc", "F_l1_emp", "F_l2_emp", "F_hess",
                      "F_hess_apriori", "F_sharp", "F_sharp_apriori", "slow"):
                v = np.array([r[b] for r in rr])
                fin = np.isfinite(v)
                ent[b + "_frac"] = float(fin.mean())
                ent[b + "_ratio_med"] = float(np.median(v[fin] / D[fin])) if fin.any() else None
                ent[b + "_mean"] = float(v[fin].mean()) if fin.all() else None
            ent["theta_med"] = float(np.median([r["theta"] for r in rr]))
            ent["theta_c_med"] = float(np.median([r["theta_c"] for r in rr]))
            ent["halfG2_mean_N_over_C"] = float(N * np.mean([r["half_G2"] for r in rr])
                                               / x["info"]["C_face"])
            ent["halfG2full_mean_N_over_Cfull"] = float(N * np.mean([0.5 * r["G2full"] for r in rr])
                                                       / x["info"]["C_full"])
            lo = [r["F_sharp_lo"] / r["half_G2"] for r in rr if r["F_sharp_lo"] > 0]
            ent["lo_frac"] = len(lo) / len(rr)
            ent["lo_over_halfG2_med"] = float(np.median(lo)) if lo else None
            ent["Delta_over_halfG2_med"] = float(np.median([r["Delta"] / r["half_G2"] for r in rr]))
            ent["sharp_over_halfG2_med"] = (float(np.median([r["F_sharp"] / r["half_G2"]
                                                             for r in rr]))
                                            if ent["F_sharp_frac"] == 1.0 else None)
            tab.append(ent)
        per[lab] = {"info": x["info"], "table": tab}
    return {"checks": chk, "violations": viol, "identities": ident, "per": per}


def figure(res, summ):
    import matplotlib.pyplot as plt

    from dtoed.plotting import use_style

    use_style()

    picks = ["block p=200 x=1", "sphere srho=1", "decay k=5"]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.9), sharey=False)
    for ax, lab in zip(axs, picks):
        x = next(r for r in res if r["label"] == lab)
        Nl = sorted({r["N"] for r in x["rows"]})
        Ns = np.array(Nl, float)
        mean = np.array([np.mean([r["Delta"] for r in x["rows"] if r["N"] == N]) for N in Nl])

        def mb(key):
            v = [np.mean([r[key] for r in x["rows"] if r["N"] == N]) for N in Nl]
            return np.array([u if np.isfinite(u) else np.nan for u in v])

        ax.loglog(Ns, mean, "k-o", ms=3, lw=1.2, label=r"$\Delta$ (mean)")
        ax.loglog(Ns, x["info"]["C_face"] / Ns, "k:", lw=1, label=r"$C/N$")
        ax.loglog(Ns, mb("slow"), "-.", color="0.6", lw=1, label="slow upper bound")
        ax.loglog(Ns, mb("F_l2"), "-s", color="0.3", ms=3, lw=1,
                  label=r"fast rate, certified $\mu_2$")
        ax.loglog(Ns, mb("F_hess"), "--^", color="0.3", ms=3, lw=1,
                  label=r"fast rate, curvature at $w_*$")
        ax.loglog(Ns, mb("F_sharp"), "-D", color="0.6", ms=3, lw=1, label="classical constant (sharp)")
        ttl = {"block p=200 x=1": r"block, $p=200$, $s\rho=1$",
               "sphere srho=1": r"sphere, $p=200$, $s\rho=1$",
               "decay k=5": r"decaying spectrum, $k=5$"}[lab]
        ax.set_title(ttl, fontsize=8)
        ax.set_xlabel(r"$N$")
    axs[0].set_ylabel(r"excess $\Delta$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = C_.HERE / "figures" / "p43_fastrate.pdf"
    meta = {"CreationDate": None, "ModDate": None}
    fig.savefig(out, metadata=meta)
    print("wrote", out)


def sci(v: float, d: int = 0) -> str:
    if v == 0 or not np.isfinite(v):
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10**e
    if round(m, d) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{d}f}\\cdot10^{{{e}}}"


def write_macros(summ):
    per = summ["per"]
    ident = summ["identities"]
    viol = summ["violations"]

    def vals(labs, key, where="last"):
        out = []
        for lab in labs:
            tab = per[lab]["table"]
            if where == "last":
                tab = tab[-1:]
            elif where == "fast":
                tab = [e for e in tab if e["N"] >= 10**5]
            out += [e[key] for e in tab if e.get(key) is not None]
        return out

    def rg(labs, key, fmt, where="last"):
        v = vals(labs, key, where)
        return fmt.format(min(v)), fmt.format(max(v))

    blocks = [k for k in per if k.startswith("block")]
    sph = [k for k in per if k.startswith("sphere")]
    dec = [k for k in per if k.startswith("decay")]
    nondec = blocks + sph
    mac = {}

    def put(name, pair):
        mac[name + "Min"], mac[name + "Max"] = pair

    mac["pFTRIdent"] = sci(max(ident["phi"], ident["e"], ident["R_repr"], ident["range"]))
    mac["pFTRIdentCount"] = str(ident["count"])
    mac["pFTRRTheta"] = f"{ident['R_over_thetaX']:.2f}"
    mac["pFTRRQc"] = f"{ident['R_over_qc']:.2f}"
    mac["pFTRSplit"] = sci(ident["split"])
    mac["pFTRRefGap"] = sci(ident["ref_gap"])
    mac["pFTRQGCert"] = f"{ident['qg_cert']:.3f}"
    mac["pFTRCurvX"] = f"{ident['curv_X']:.2f}"
    mac["pFTRCurvXp"] = f"{ident['curv_Xp']:.2f}"
    mac["pFTRZetaBd"] = f"{ident['zeta_bd']:.2f}"
    mac["pFTRHessFD"] = sci(ident["hess_fd"])
    mac["pFTRNuDstar"] = f"{ident['nu_over_Dstar_s']:.2f}"
    mac["pFTRDraws"] = str(sum(SEEDS[k.split()[0]] * len(per[k]["table"]) for k in per))
    mac["pFTRViolations"] = "none" if max(viol.values()) <= 0 else sci(max(viol.values()))
    put("pFTRDeltaHalfG", rg(list(per), "Delta_over_halfG2_med", "{:.2f}", "fast"))
    put("pFTRCRatio", rg(list(per), "NmeanOverC", "{:.2f}"))
    put("pFTRBlockSharp", rg(blocks, "F_sharp_ratio_med", "{:.2f}"))
    put("pFTRHess", rg(nondec, "F_hess_ratio_med", "{:.1f}"))
    put("pFTRHessDecay", rg(dec, "F_hess_ratio_med", "{:.0f}"))
    put("pFTRBlockLtwo", rg(blocks, "F_l2_ratio_med", "{:.0f}"))
    put("pFTRSphereLtwo", rg(sph, "F_l2_ratio_med", "{:.0f}"))
    put("pFTRDecayLtwo", rg(dec, "F_l2_ratio_med", "{:.0f}"))
    put("pFTRBlockLone", rg(blocks, "F_l1_ratio_med", "{:.0f}"))
    put("pFTREmp", rg(list(per), "F_l2_emp_ratio_med", "{:.1f}"))
    put("pFTRLo", rg(blocks, "lo_over_halfG2_med", "{:.2f}"))
    put("pFTRDecaySharp", rg([k for k in dec if per[k]["table"][-1]["F_sharp_frac"] == 1.0],
                             "F_sharp_ratio_med", "{:.1f}"))
    put("pFTRSlowFast", rg(list(per), "slow_ratio_med", "{:.0f}"))
    for k, name in ((0, "Zero"), (5, "Five"), (20, "Twenty")):
        mac[f"pFTRCdecay{name}"] = f"{per[f'decay k={k}']['info']['C_face']:.1f}"
        mac[f"pFTRCfulldecay{name}"] = f"{per[f'decay k={k}']['info']['C_full']:.1f}"
    gm = [per[k]["info"]["gamma_min"] for k in sph]
    mac["pFTRSphereGammaMin"], mac["pFTRSphereGammaMax"] = sci(min(gm), 1), sci(max(gm), 1)
    mac["pFTRDecayGamma"] = f"{per['decay k=0']['info']['gamma_min']:.3f}"
    dfok = sorted({lab for lab in per for e in per[lab]["table"] if e["F_l1_df_frac"] > 0})
    mac["pFTRDfCases"] = ", ".join(dfok) if dfok else "none"
    (C_.HERE.parent / "theory" / "generated" / "p43_fastrate.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))


def main():
    ident = check_identities()
    print("identities", ident, flush=True)
    order = sorted(SPECS, key=lambda sp: -(sp[1][0] if sp[0] == "block" else 0))
    with Pool(4) as pool:
        res = pool.map(run, order, chunksize=1)
    res = sorted(res, key=lambda x: [label(s) for s in SPECS].index(x["label"]))
    summ = summarize(res, ident)
    arrays = {"Ns": np.array(NS)}
    repro.save_run(C_.HERE / "results" / "p43_fastrate", arrays, seed=4303,
                   settings={"Ns": NS, "seeds": SEEDS, "specs": [list(s) for s in SPECS],
                             "solver_tol": SOLVER_TOL},
                   summary=summ, results=res)
    print(json.dumps({k: summ[k] for k in ("checks", "violations", "identities")}, indent=1))
    write_macros(summ)
    figure(res, summ)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Phase 4.3 check of the fast-rate theorems. Without "
                                 "options: the full run.")
    ap.add_argument("--figure-only", action="store_true",
                    help="redraw the figure and rewrite the macros from results/ only")
    if ap.parse_args().figure_only:
        d = json.loads((C_.HERE / "results" / "p43_fastrate.json").read_text())
        write_macros(d["summary"])
        figure(d["results"], d["summary"])
    else:
        main()
