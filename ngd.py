import torch
import copy
from torch import nn
from torch.func import functional_call
from torch.autograd.functional import vjp, jvp
import math
from dataclasses import dataclass

# -----------------------------
# Utils: params <-> vector
# -----------------------------
def params_to_vec_and_dict(model: nn.Module):
    names, tensors = [], []
    for n, p in model.named_parameters():
        names.append(n)
        tensors.append(p)
    vec = torch.cat([t.reshape(-1) for t in tensors])
    shapes = [t.shape for t in tensors]
    numels = [t.numel() for t in tensors]
    return vec, names, shapes, numels

def vec_to_param_dict(vec, names, shapes, numels):
    out, i = {}, 0
    for n, sh, m in zip(names, shapes, numels):
        out[n] = vec[i:i+m].view(sh)
        i += m
    return out

def set_params_from_vec_(model, v_new, names, shapes, numels):
    p_dict = vec_to_param_dict(v_new, names, shapes, numels)
    with torch.no_grad():
        for n, param in model.named_parameters():
            param.copy_(p_dict[n])

# -----------------------------
# Logging helper
# -----------------------------
@dataclass
class NGDLog:
    it: int
    loss_old: float
    loss_new: float
    loss_improve: float
    grad_norm: float
    natgrad_norm: float
    step_norm: float
    alpha_full: float
    alpha_used: float
    pred_kl_damped: float
    pred_kl_undamped: float
    meas_kl: float
    cg_rel_resid: float
    cg_iters_used: int
    accepted: bool

def _f(x):  # safe float
    return float(x.detach().cpu().item()) if torch.is_tensor(x) else float(x)

# -----------------------------
# Conjugate Gradient (SPD)
# -----------------------------
def cg_solve(Fvp, b, iters=25, tol=1e-10, rel_tol=None, x0=None, log_residuals=False):
    """
    Solve A x = b with CG where A is represented via Fvp(v)=A v.
    Returns x, (iters_used, rel_resid, residual_list)
    """
    device = b.device
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - Fvp(x)
    p = r.clone()
    rr = torch.dot(r, r)

    b_norm = b.norm().clamp_min(1e-12)
    residuals = []

    for k in range(1, iters + 1):
        Ap = Fvp(p)
        denom = torch.dot(p, Ap).clamp_min(1e-12)
        alpha = rr / denom
        x = x + alpha * p
        r = r - alpha * Ap
        rr_new = torch.dot(r, r)

        if log_residuals:
            residuals.append(_f(rr_new.sqrt()))

        # stopping
        if rr_new.sqrt() < tol:
            rr = rr_new
            iters_used = k
            break
        if rel_tol is not None:
            if rr_new.sqrt() / b_norm < rel_tol:
                rr = rr_new
                iters_used = k
                break

        beta = rr_new / rr.clamp_min(1e-30)
        p = r + beta * p
        rr = rr_new
    else:
        iters_used = iters

    rel_resid = _f((r.norm() / b_norm).clamp_min(0.0))
    return x, iters_used, rel_resid, residuals

# -----------------------------
# "Measured KL" on old states
# -----------------------------
@torch.no_grad()
def measured_local_kl_on_old_states(model_new, model_old, x_batch, t_batch):
    u_old = model_old(x_batch, t_batch)
    u_new = model_new(x_batch, t_batch)
    return (u_new - u_old).square().mean()

# -----------------------------
# Main NGD step (with logging)
# -----------------------------
def natural_gradient_step(
    *,
    it: int,
    model: nn.Module,
    x_batch: torch.Tensor,
    t_batch: torch.Tensor,
    a_batch: torch.Tensor,
    grads: torch.Tensor,            # flattened gradient wrt params (same shape as vec)
    max_kl: float,
    cg_iters: int,
    damping: float,
    cg_tol: float,
    cg_rel_tol: float ,
    eps_step: float,                # TRPO-style epsilon for the quadratic model
    sigma: float = 1.0,
    ld: float = 1.0,
    accept_ratio: float = 1e-4,
    backtrack: float = 0.5,
    max_backtracks: int = 12,
    log_cg_residuals: bool = True,
):
    """
    Returns: new_loss_value (float), log (NGDLog)
    """

    old_model = copy.deepcopy(model).eval()

    vec, names, shapes, numels = params_to_vec_and_dict(model)
    
    bs = x_batch.shape[0]
    dim = x_batch.shape[1]

    # Define f(theta_vec) -> controls u(theta; x,t) as a flat vector output
    def f(theta_vec):
        p_dict = vec_to_param_dict(theta_vec, names, shapes, numels)
        u = functional_call(model, p_dict, (x_batch, t_batch))
        return u  # shape: (B, dim). fine.

    # Fisher/Gauss-Newton-ish operator: (1/1000) J^T J v + damping*v
    def Fvp(v):
        _, Jv = jvp(f, (vec,), (v,), create_graph=False)
        # NOTE: vjp returns (output, vjp_fn) in torch.func, but torch.autograd.functional.vjp
        # returns (output, vjp_result). Your usage seems to work in your env; keep as-is.
        (_, JTJv) = vjp(f, (vec), Jv)
        return (JTJv / bs / dim) + damping * v

    g = grads.detach()  # ensure no graph
    grad_norm = g.norm().clamp_min(1e-12)

    # CG solve
    p, cg_used, cg_rel_resid, cg_residuals = cg_solve(
        Fvp, g, iters=cg_iters, tol=cg_tol, rel_tol=cg_rel_tol, x0=None, log_residuals=log_cg_residuals
    )

    natgrad_norm = p.norm().clamp_min(1e-12)

    # Quadratic forms (consistent with damped operator / undamped metric)
    # damped: p^T g = p^T (F + damping I) p
    quad_damped = torch.dot(p, g).clamp_min(1e-12)
    # undamped: p^T F p = p^T g - damping ||p||^2
    quad_undamped = (torch.dot(p, g) - damping * torch.dot(p, p)).clamp_min(1e-12)

    pred_kl_damped =  quad_damped
    

    # TRPO-style scaling (use undamped unless you intentionally constrain the damped metric)
    alpha_full = math.sqrt(2.0 * eps_step / _f(quad_undamped))

    step_dir = -p  # descent direction
    step_norm = (alpha_full * natgrad_norm).item()

    # Loss on fixed old states (this is what you’re line-searching on)
    with torch.no_grad():
        loss_old = (old_model(x_batch, t_batch) + a_batch * sigma / ld).square().mean()

    accepted = False
    alpha = alpha_full
    loss_new = loss_old
    

    # Line search
    for bt in range(max_backtracks):
        v_cand = vec + alpha * step_dir
        set_params_from_vec_(model, v_cand, names, shapes, numels)
        model.eval()

        with torch.no_grad():
            kl_meas = measured_local_kl_on_old_states(model, old_model, x_batch, t_batch)
            loss_new = (model(x_batch, t_batch) + a_batch * sigma / ld).square().mean()

        # acceptance: KL constraint + sufficient decrease
        sufficient_decrease = loss_new <= loss_old - accept_ratio * loss_old.abs()
        if (kl_meas <= max_kl) and sufficient_decrease:
            accepted = True
            break

        alpha *= backtrack

    if not accepted:
        # revert
        set_params_from_vec_(model, vec, names, shapes, numels)
        with torch.no_grad():
            loss_new = loss_old
            kl_meas = torch.tensor(0.0, device=loss_old.device)

    loss_improve = (loss_old - loss_new)

    # predicted improvement (first-order, along step_dir)
    # step = alpha * (-p), so predicted decrease ≈ -g^T step = alpha * g^T p
    pred_improve = alpha * torch.dot(g, p)
    pred_kl_undamped =  alpha * alpha* quad_undamped

    # Print a compact log block
    print(
        f"[NGD it={it:04d}] "
        f"loss_old={_f(loss_old):.4f} loss_new={_f(loss_new):.4f} "
        f"Δ={_f(loss_improve):+.4f} "
        f"|g|={_f(grad_norm):.3e} |p|={_f(natgrad_norm):.3e} "
        f"alpha_full={alpha_full:.3e} alpha_used={alpha:.3e} "
        f"step_norm={_f(alpha*natgrad_norm):.3e} "
        f"predKL(und)={_f(pred_kl_undamped):.3e} predKL(dmp)={_f(pred_kl_damped):.3e} "
        f"measKL={_f(kl_meas):.3e} "
        f"cg_rel_res={cg_rel_resid:.2e} cg_iters={cg_used} "
        f"accepted={accepted}"
    )

    if log_cg_residuals and len(cg_residuals) > 0:
        # show a short tail of CG residuals
        tail = cg_residuals[-min(8, len(cg_residuals)):]
        print(f"  CG residual tail: {tail}")

    log = NGDLog(
        it=it,
        loss_old=_f(loss_old),
        loss_new=_f(loss_new),
        loss_improve=_f(loss_improve),
        grad_norm=_f(grad_norm),
        natgrad_norm=_f(natgrad_norm),
        step_norm=_f(alpha*natgrad_norm),
        alpha_full=float(alpha_full),
        alpha_used=float(alpha),
        pred_kl_damped=_f(pred_kl_damped),
        pred_kl_undamped=_f(pred_kl_undamped),
        meas_kl=_f(kl_meas),
        cg_rel_resid=float(cg_rel_resid),
        cg_iters_used=int(cg_used),
        accepted=bool(accepted),
    )

    return _f(loss_new), log
