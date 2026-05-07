import copy
import math
import torch
from torch import nn
from dataclasses import dataclass
from ngd import NGDLog, _f, params_to_vec_and_dict, set_params_from_vec_, measured_local_kl_on_old_states


def _collect_kfac_factors(model, x_batch, t_batch, a_batch, sigma=1.0, ld=1.0):
    """
    Run one forward+backward pass with hooks to collect per-layer
    KFAC factors: A = E[a a^T], G = E[g g^T].
    Returns dict mapping layer_name -> (A_factor, G_factor).
    """
    acts = {}
    grad_outs = {}
    hooks = []

    for layer_name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear):
            continue

        def fwd_hook(n):
            def hook(m, inp, _out):
                a = inp[0].detach()
                if m.bias is not None:
                    a = torch.cat([a, torch.ones(a.shape[0], 1, device=a.device, dtype=a.dtype)], dim=1)
                acts[n] = a
            return hook

        def bwd_hook(n):
            def hook(_m, _gin, gout):
                grad_outs[n] = gout[0].detach()
            return hook

        hooks.append(layer.register_forward_hook(fwd_hook(layer_name)))
        hooks.append(layer.register_full_backward_hook(bwd_hook(layer_name)))

    model.train()
    model.zero_grad()
    preds = model(x_batch, t_batch)
    loss = (preds + a_batch * sigma / ld).square().mean()
    loss.backward()
    model.zero_grad()

    for h in hooks:
        h.remove()

    factors = {}
    for name in acts:
        if name not in grad_outs:
            continue
        A_mat = acts[name]
        G_mat = grad_outs[name]
        B = A_mat.shape[0]
        factors[name] = (A_mat.T @ A_mat / B, G_mat.T @ G_mat / B)

    return factors


def _kfac_nat_grad(model, names, shapes, numels, grads, factors, damping):
    """
    Apply KFAC inverse to the gradient vector.
    Uses pi-adjusted damping per layer.
    Falls back to gradient / damping for any uncovered parameters.
    """
    offset = 0
    grad_by_name = {}
    for name, shape, numel in zip(names, shapes, numels):
        grad_by_name[name] = grads[offset:offset + numel].view(shape)
        offset += numel

    nat_by_name = {}

    for layer_name, layer in model.named_modules():
        if not isinstance(layer, nn.Linear) or layer_name not in factors:
            continue

        A_fac, G_fac = factors[layer_name]
        in_d, out_d = A_fac.shape[0], G_fac.shape[0]
        dev = A_fac.device

        # Pi-adjusted damping
        pi = ((A_fac.trace() / in_d) / (G_fac.trace() / out_d).clamp_min(1e-8)).clamp_min(1e-8).sqrt()
        da = (damping ** 0.5) * pi
        dg = (damping ** 0.5) / pi

        A_inv = torch.linalg.inv(A_fac + da * torch.eye(in_d, device=dev))
        G_inv = torch.linalg.inv(G_fac + dg * torch.eye(out_d, device=dev))

        w_name = layer_name + '.weight'
        b_name = layer_name + '.bias'

        if w_name not in grad_by_name:
            continue

        gW = grad_by_name[w_name]  # out x in

        if layer.bias is not None and b_name in grad_by_name:
            gWb = torch.cat([gW, grad_by_name[b_name].unsqueeze(1)], dim=1)  # out x (in+1)
            nWb = G_inv @ gWb @ A_inv
            nat_by_name[w_name] = nWb[:, :-1]
            nat_by_name[b_name] = nWb[:, -1]
        else:
            nat_by_name[w_name] = G_inv @ gW @ A_inv

    # Fallback for any uncovered parameters
    for name in names:
        if name not in nat_by_name:
            nat_by_name[name] = grad_by_name[name] / damping

    return torch.cat([nat_by_name[n].reshape(-1) for n in names])


def kfac_natural_gradient_step(
    *,
    it: int,
    model: nn.Module,
    x_batch: torch.Tensor,
    t_batch: torch.Tensor,
    a_batch: torch.Tensor,
    grads: torch.Tensor,
    max_kl: float,
    damping: float,
    eps_step: float,
    sigma: float = 1.0,
    ld: float = 1.0,
    accept_ratio: float = 1e-4,
    backtrack: float = 0.5,
    max_backtracks: int = 12,
):
    old_model = copy.deepcopy(model).eval()
    vec, names, shapes, numels = params_to_vec_and_dict(model)

    factors = _collect_kfac_factors(model, x_batch, t_batch, a_batch, sigma=sigma, ld=ld)
    nat_vec = _kfac_nat_grad(model, names, shapes, numels, grads.detach(), factors, damping)

    g = grads.detach()
    quad = torch.dot(g, nat_vec).clamp_min(1e-12)
    alpha_full = math.sqrt(2.0 * eps_step / _f(quad))
    step_dir = -nat_vec

    with torch.no_grad():
        loss_old = (old_model(x_batch, t_batch) + a_batch).square().mean()

    accepted = False
    alpha = alpha_full
    loss_new = loss_old
    kl_meas = torch.tensor(0.0, device=x_batch.device)

    for _ in range(max_backtracks):
        v_cand = vec + alpha * step_dir
        set_params_from_vec_(model, v_cand, names, shapes, numels)
        model.eval()
        with torch.no_grad():
            kl_meas = measured_local_kl_on_old_states(model, old_model, x_batch, t_batch)
            loss_new = (model(x_batch, t_batch) + a_batch).square().mean()
        if kl_meas <= max_kl and loss_new <= loss_old - accept_ratio * loss_old.abs():
            accepted = True
            break
        alpha *= backtrack

    if not accepted:
        set_params_from_vec_(model, vec, names, shapes, numels)
        with torch.no_grad():
            loss_new = loss_old
            kl_meas = torch.tensor(0.0)

    loss_improve = loss_old - loss_new
    pred_kl = alpha ** 2 * quad

    print(
        f"[KFAC it={it:04d}] loss_old={_f(loss_old):.4f} loss_new={_f(loss_new):.4f} "
        f"Δ={_f(loss_improve):+.4f} |g|={_f(g.norm()):.3e} |p|={_f(nat_vec.norm()):.3e} "
        f"alpha_full={alpha_full:.3e} alpha_used={alpha:.3e} "
        f"predKL={_f(pred_kl):.3e} measKL={_f(kl_meas):.3e} accepted={accepted}"
    )

    log = NGDLog(
        it=it, loss_old=_f(loss_old), loss_new=_f(loss_new),
        loss_improve=_f(loss_improve), grad_norm=_f(g.norm()),
        natgrad_norm=_f(nat_vec.norm()), step_norm=_f(alpha * nat_vec.norm()),
        alpha_full=float(alpha_full), alpha_used=float(alpha),
        pred_kl_damped=_f(pred_kl), pred_kl_undamped=_f(pred_kl),
        meas_kl=_f(kl_meas), cg_rel_resid=0.0, cg_iters_used=0,
        accepted=bool(accepted),
    )

    return _f(loss_new), log
