import torch
from matplotlib import pyplot as plt
import os
from torchdiffeq import odeint

import torch
import math

def save_plot_snapshot(path, **tensors):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pack = {}
    for k, v in tensors.items():
        if torch.is_tensor(v):
            pack[k] = v.detach().cpu()
        else:
            pack[k] = v
    torch.save(pack, path)
    
import torch

def make_toy_gmm(
    dim: int,
    n_components: int = 10,
    separation: float = 2.5,
    cov_scale: float = 1,
    anisotropy: float = 0.0,
    low_rank=None,
    weight_concentration: float = 0.3,
    seed=0,
    device="cpu",
):
    # Local generator (no global RNG mutation)
    g = None
    if seed is not None:
        g = torch.Generator(device=device)
        g.manual_seed(int(seed))

    means = separation * torch.randn(n_components, dim, device=device, generator=g)

    covs = (cov_scale**2) * torch.eye(dim, device=device)[None].repeat(n_components, 1, 1)

    # Dirichlet sampling without touching global RNG: sample Gammas w/ generator
    alpha = weight_concentration * torch.ones(n_components, device=device)
    gamma = torch._standard_gamma(alpha, generator=g)  # shape: (n_components,)
    weights = gamma / gamma.sum()

    return means, covs, weights


@torch.no_grad()
def l2_gap_vs_optimal_controls(net, x_traj, normalized_ts, optimal_controls):
    x_traj = x_traj[:-1,:,:]
    normalized_ts = normalized_ts[:-1]
    
    T, B, d = x_traj.shape
    x_batch = x_traj.reshape(T * B, d)
    t_batch = normalized_ts[:, None].expand(T, B).reshape(T * B, 1)

    pred = net(x_batch, t_batch).reshape(T, B, d)
    opt = optimal_controls.reshape(T, B, d)
    return  (pred - opt).pow(2).sum(dim=-1).mean().item()


def adjoint_solve(process,x_traj,scheduler):
    
    K = scheduler.K
    dt = 1/K
    ts = scheduler.ts.clone()
    
    
    a_T = process.grad_g(x_traj[-1])

    def adj_rhs(t, a):
        ti = int(t.item())
        nabla_f = process.grad_f(x_traj[ti])
        nabla_b = process.nabla_b(x_traj[ti])

        return -(torch.einsum("bi,ji->bj", a, nabla_b) + nabla_f)*dt

    rev_ts = torch.flip(ts, dims=[0])
    a_traj_rev = odeint(adj_rhs, a_T, rev_ts, method="euler")
    a_traj = torch.flip(a_traj_rev, dims=[0])
    
    return a_traj

def adjoint_solve_terminal(process,x_traj,scheduler):
    
    K = scheduler.K
    dt = 1/K
    ts = scheduler.ts.clone()
    
    
    a_T = process.grad_g(x_traj[-1])

    a_traj = a_T.unsqueeze(0).expand(K+1, -1, -1).contiguous()
    return a_traj




def plot_trajectories(x_trajs, plot_title=None, fig_dir=None):
    x_traj_numpy = x_trajs.detach().cpu().numpy()
    T, B, d = x_traj_numpy.shape  # (T, B, d)
    B = min(B, 100)

    fig = plt.figure()

    for i in range(B):
        plt.plot(x_traj_numpy[:, i, :])

    plt.ylim((-10, 10))
    plt.title(plot_title if plot_title else "Trajectories")
    plt.xlabel("Time")

    
    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        plt.savefig(f"{fig_dir}/{plot_title}.jpg", dpi=200, bbox_inches="tight")

    return fig



def plot_trajectories_with_terminal_hist(
    x_trajs,
    plot_title=None,
    fig_dir=None,
    max_trajs=100,
    ylim=(-10, 10),
    bins=60,
    hist_mode="flatten",   # "flatten" or "per_dim"
    density=True
):
    """
    x_trajs: (T,B,d) torch tensor
    hist_mode:
      - "flatten": histogram over all dims and trajectories at final time
      - "per_dim": histogram per dimension (overlay), can be busy for large d
    """
    x = x_trajs.detach().cpu().numpy()  # (T,B,d)
    T, B, d = x.shape
    Bp = min(B, max_trajs)

    fig = plt.figure(figsize=(10, 4))
    gs = fig.add_gridspec(1, 2, width_ratios=[3.5, 1.2], wspace=0.15)

    # ---- left: trajectories ----
    ax_traj = fig.add_subplot(gs[0, 0])
    for i in range(Bp):
        ax_traj.plot(x[:, i, 0])  # plots each dim as separate line per traj
    ax_traj.set_ylim(ylim)
    ax_traj.set_title(plot_title if plot_title else "Trajectories")
    ax_traj.set_xlabel("Time")
    ax_traj.set_ylabel("State")

    # ---- right: terminal histogram (rotated 90° = horizontal bars) ----
    ax_hist = fig.add_subplot(gs[0, 1], sharey=ax_traj)

    xT = x[-1]  # (B,d)

    if hist_mode == "flatten":
        vals = xT[:,0]
        ax_hist.hist(vals, bins=bins, density=density, orientation="horizontal")
    elif hist_mode == "per_dim":
        # overlay per-dim hists (can be cluttered if d is big)
        for j in range(d):
            ax_hist.hist(xT[:, j], bins=bins, density=density, orientation="horizontal", alpha=0.3)
    else:
        raise ValueError("hist_mode must be 'flatten' or 'per_dim'")

    ax_hist.set_title("hist(x_T)")
    ax_hist.set_xlabel("Density" if density else "Count")
    ax_hist.tick_params(axis="y", labelleft=True)  # keep shared y but hide labels
    ax_hist.grid(False)

    # ---- save ----
    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        name = plot_title if plot_title else "trajectories"
        fig.savefig(os.path.join(fig_dir, f"{name}.jpg"), dpi=200, bbox_inches="tight")

    return fig


    
def compute_cost(x_trajs,ld,P,Q,controls=None):
    """    
    :param x_trajs: (K,n_trajs,dim)
    :param P: (dim,dim)
    :param Q: (dim,dim)
    
    """
    state_cost = torch.einsum("tbi,ij,tbj->b", x_trajs, P, x_trajs)
    terminal_cost = torch.einsum("bi,ij,bj->b",x_trajs[-1],Q,x_trajs[-1])
    
    if controls is not None:
        control_cost = 0.5*ld*torch.einsum("tbi,tbi->b",controls,controls)
        return (state_cost + terminal_cost + control_cost).mean(), (state_cost + terminal_cost + control_cost).std()
    else:
        return (state_cost + terminal_cost).mean(), (state_cost + terminal_cost).std()
    
import os
import math
import numpy as np
import torch
import matplotlib.pyplot as plt


def plot_gmm_with_samples(
    x_trajs,                   # (T,B,d) torch
    gmm_means,                 # (M,d)
    gmm_covs,                  # (M,d,d)
    gmm_weights,               # (M,)
    dims=(0,),                 # (k,) => 1D; (k,l) => 2D
    which="terminal",          # "terminal" | "all" | int timestep
    max_points=3000,
    grid_lim=(-8, 8),
    resolution=250,
    contour_levels=12,
    plot_title="GMM + samples",
    fig_dir=None,
):
    """
    Makes a separate matplotlib figure:
      - If dims=(k,): plots 1D GMM marginal pdf + overlays samples as rug/scatter on x-axis
      - If dims=(k,l): plots 2D GMM contour + overlays samples as scatter

    which:
      - "terminal": use x_T
      - "all": flatten all timesteps (subsampled)
      - int: use that timestep index
    """
    # ---- tensorize params on CPU for plotting math ----
    x = x_trajs.detach().cpu().numpy()   # (T,B,d)
    T, B, d = x.shape

    means = torch.as_tensor(gmm_means, dtype=torch.float64).cpu()  # (M,d)
    covs  = torch.as_tensor(gmm_covs,  dtype=torch.float64).cpu() # (M,d,d)
    w     = torch.as_tensor(gmm_weights, dtype=torch.float64).cpu()
    w = torch.clamp(w, min=0)
    w = w / (w.sum() + 1e-12)
    M = means.shape[0]

    # ---- pick samples from trajectory ----
    if which == "terminal":
        pts = x[-1]                 # (B,d)
    elif which == "all":
        pts = x.reshape(-1, d)      # (T*B,d)
    elif isinstance(which, int):
        pts = x[which]              # (B,d)
    else:
        raise ValueError('which must be "terminal", "all", or an int timestep index')

    # subsample for speed/clarity
    if pts.shape[0] > max_points:
        idx = np.random.choice(pts.shape[0], size=max_points, replace=False)
        pts = pts[idx]

    fig = plt.figure(figsize=(6.5, 5.5))
    ax = fig.add_subplot(1, 1, 1)

    # =======================
    # 1D: pdf + rug samples
    # =======================
    if len(dims) == 1:
        k = dims[0]
        xs = np.linspace(grid_lim[0], grid_lim[1], resolution)

        # compute 1D marginal mixture pdf using component marginal variance Σ[k,k]
        pdf = np.zeros_like(xs, dtype=np.float64)
        for m in range(M):
            mu = float(means[m, k].item())
            var = float(covs[m, k, k].item())
            var = max(var, 1e-12)
            sig = math.sqrt(var)
            # Normal pdf
            pdf_m = (1.0 / (sig * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((xs - mu) / sig) ** 2)
            pdf += float(w[m].item()) * pdf_m

        ax.plot(xs, pdf)
        ax.set_title(plot_title)
        ax.set_xlabel(f"x[{k}]")
        ax.set_ylabel("density")

        # overlay samples (as rug / jittered dots near 0)
        samp = pts[:, k]

        # histogram (density normalized!)
        ax.hist(
            samp,
            bins=60,
            density=True,
            alpha=0.4
        )

        # overlay true density
        ax.plot(xs, pdf, linewidth=2)

        ax.set_title(plot_title)
        ax.set_xlabel(f"x[{k}]")
        ax.set_ylabel("density")
        ax.set_xlim(grid_lim)

    # =======================
    # 2D: contours + scatter
    # =======================
    elif len(dims) == 2:
        i, j = dims
        xs = np.linspace(grid_lim[0], grid_lim[1], resolution)
        ys = np.linspace(grid_lim[0], grid_lim[1], resolution)
        X, Y = np.meshgrid(xs, ys)
        Z = np.zeros_like(X, dtype=np.float64)

        # mixture density on grid in the (i,j) projection
        for m in range(M):
            mu = means[m, [i, j]].numpy()                 # (2,)
            Sigma = covs[m][np.ix_([i, j], [i, j])].numpy()  # (2,2)
            Sigma = Sigma + 1e-10 * np.eye(2)

            inv = np.linalg.inv(Sigma)
            logdet = np.log(np.linalg.det(Sigma))

            dx = X - mu[0]
            dy = Y - mu[1]
            quad = inv[0, 0] * dx * dx + 2.0 * inv[0, 1] * dx * dy + inv[1, 1] * dy * dy
            logp = -0.5 * (2.0 * np.log(2.0 * np.pi) + logdet + quad)
            Z += float(w[m].item()) * np.exp(logp)

        ax.contour(X, Y, Z, levels=contour_levels)
        ax.set_title(plot_title)
        ax.set_xlabel(f"x[{i}]")
        ax.set_ylabel(f"x[{j}]")
        ax.set_aspect("equal", adjustable="box")

        # overlay samples
        ax.scatter(pts[:, i], pts[:, j], s=10, alpha=0.35)

    else:
        raise ValueError("dims must be (k,) for 1D or (k,l) for 2D")

    # ---- save ----
    if fig_dir is not None:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, f"{plot_title}.jpg"), dpi=200, bbox_inches="tight")

    return fig

def sample_gmm(n: int, means: torch.Tensor, covs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    n      : number of samples
    means  : (M, d)
    covs   : (M, d, d)
    weights: (M,)  — will be normalized if not already
    returns: (n, d)
    """
    w = weights / weights.sum()
    idx = torch.multinomial(w, n, replacement=True)       # (n,)
    chosen_means = means[idx]                              # (n, d)
    chosen_covs  = covs[idx]                              # (n, d, d)
    L = torch.linalg.cholesky(chosen_covs)                # (n, d, d)
    z = torch.randn(n, means.shape[1], device=means.device)
    return chosen_means + torch.einsum("nij,nj->ni", L, z)


def log_prob_gmm(x: torch.Tensor, means: torch.Tensor, covs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    x      : (B, d)
    means  : (M, d)
    covs   : (M, d, d)
    weights: (M,)
    returns: (B,)  log p(x)
    """
    w = weights / weights.sum()
    M, d = means.shape

    prec = torch.linalg.inv(covs)                                          # (M, d, d)
    log_det = torch.logdet(covs)                                           # (M,)
    log_norm = -0.5 * (d * math.log(2 * math.pi) + log_det)               # (M,)
    logw = torch.log(w)                                                    # (M,)

    delta = x[:, None, :] - means[None, :, :]                             # (B, M, d)
    mahal = torch.einsum("bmd,mdn,bmn->bm", delta, prec, delta)           # (B, M)

    log_terms = logw[None, :] + log_norm[None, :] - 0.5 * mahal          # (B, M)
    return torch.logsumexp(log_terms, dim=1)                               # (B,)

def eval_sample_quality(x_terminal, means, covs, weights, n_ref=5000, sinkhorn=True, device="cpu"):
    metrics = {}

    with torch.no_grad():
        nll = -log_prob_gmm(x_terminal, means, covs, weights).mean()
    metrics["eval/nll"] = nll.item()

    ref = sample_gmm(n_ref, means, covs, weights).to(device)
    gen = x_terminal[:n_ref].to(device)

    # metrics["eval/mmd"] = _mmd_rbf(gen, ref).item()  # temporarily disabled

    if sinkhorn:
        try:
            from geomloss import SamplesLoss
            metrics["eval/sinkhorn"] = SamplesLoss("sinkhorn", p=2, blur=0.05, backend='tensorized')(gen, ref).item()
        except ImportError:
            pass

    return metrics


def _mmd_rbf(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Unbiased MMD^2 with RBF kernel, median bandwidth heuristic."""
    def _sq_dists(a, b):
        # ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a@b^T  — O(N*M) not O(N*M*d)
        return (a.pow(2).sum(-1, keepdim=True)
                + b.pow(2).sum(-1).unsqueeze(0)
                - 2 * a @ b.T)

    def _kernel(a, b, sigma):
        return torch.exp(-_sq_dists(a, b) / (2 * sigma ** 2))

    # median heuristic on a subsample for speed
    sub = x[:500]
    dists = torch.pdist(sub)
    sigma = dists.median().clamp(min=1e-3)

    kxx = _kernel(x, x, sigma).mean()
    kyy = _kernel(y, y, sigma).mean()
    kxy = _kernel(x, y, sigma).mean()
    return kxx + kyy - 2 * kxy