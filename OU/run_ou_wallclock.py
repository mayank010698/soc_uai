import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import time
import torch
from matplotlib import pyplot as plt

from SOC.controller import NeuralSDE, OU_Optimal_Control
from SOC.utils import (
    plot_trajectories, adjoint_solve,
    l2_gap_vs_optimal_controls, save_plot_snapshot,
)
from SOC.process import QuadraticOU
from SOC.scheduler import NoiseScheduler
from ngd import natural_gradient_step
from kfac import kfac_natural_gradient_step

import wandb
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="./configs/", config_name=None)
def main(cfg: DictConfig):
    method = cfg.method
    cg_iters = cfg.ngd.cg_iters
    if method == "ngd":
        default_name = f"ngd_cg{cg_iters}"
    elif method == "kfac":
        default_name = f"kfac_damp{cfg.ngd.damping}"
    else:
        default_name = f"adam_lr{cfg.adam.lr}"
    run_name = cfg.wandb.run_name if cfg.wandb.run_name not in ("wallclock_run", "seeds_run", "") else default_name

    wandb.init(
        mode=cfg.wandb.mode,
        project=cfg.wandb.wandb_proj,
        name=run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    torch.manual_seed(cfg.seed)
    device = f"cuda:{cfg.gpu_id}" if torch.cuda.is_available() else "cpu"

    process = QuadraticOU(
        coeff_A=cfg.coeffA,
        coeff_P=cfg.coeffP,
        coeff_Q=cfg.coeffQ,
        init_mean=cfg.init_mean,
        init_std=cfg.init_std,
        sigma=cfg.sigma,
        dim=cfg.dim,
        device=device,
    )

    scheduler = NoiseScheduler(K=cfg.num_steps, device=device)

    controller = NeuralSDE(
        input_dim=cfg.dim,
        hidden_dim=cfg.neural.hidden_dim,
        num_layers=cfg.neural.num_layers,
        K=cfg.num_steps,
        device=device,
    )

    # Optimal controller for L2 error evaluation
    oc = OU_Optimal_Control(ld=cfg.ld, process=process, ts=scheduler.ts)

    if method == "adam":
        optimizer = torch.optim.Adam(
            params=controller.net.parameters(), lr=cfg.adam.lr
        )

    wall_clock = 0.0

    for it in range(cfg.niters):
        # ---- timed region ----
        t0 = time.perf_counter()

        x_traj, controls_it = process.stochastic_trajectories(
            n_trajs=cfg.ntrajs, ts=scheduler.ts, controller=controller
        )

        cost_mean, cost_std = process.compute_cost(
            x_trajs=x_traj,
            ld=cfg.ld,
            normalized_ts=scheduler.normalized_ts,
            controls=controls_it,
        )

        a_traj = adjoint_solve(process=process, x_traj=x_traj, scheduler=scheduler)

        B = x_traj.shape[1]
        x_batch = x_traj.reshape(-1, cfg.dim)
        a_batch = a_traj.reshape(-1, cfg.dim)
        t_batch = scheduler.ts.clone()[:, None].expand(cfg.num_steps + 1, B).reshape(-1, 1)

        controller.net.train()
        preds = controller.net(x_batch, t_batch)
        loss = (preds + a_batch).square().mean()

        if method == "adam":
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads = torch.cat(
                [p.grad.flatten().detach().clone() for p in controller.net.parameters()], dim=0
            )
            optimizer.step()
            loss_after = loss.item()
            ngd_log = None
        else:
            controller.net.zero_grad(set_to_none=True)
            loss.backward()
            grads = torch.cat(
                [p.grad.flatten().detach().clone() for p in controller.net.parameters()], dim=0
            )
            controller.net.zero_grad(set_to_none=True)
            if method == "kfac":
                loss_after, ngd_log = kfac_natural_gradient_step(
                    it=it,
                    model=controller.net,
                    x_batch=x_batch,
                    t_batch=t_batch,
                    a_batch=a_batch,
                    grads=grads,
                    max_kl=cfg.ngd.max_kl,
                    damping=cfg.ngd.damping,
                    eps_step=cfg.ngd.max_kl,
                    accept_ratio=cfg.ngd.accept_ratio,
                    backtrack=cfg.ngd.ratio_backtrack,
                    max_backtracks=cfg.ngd.backtracks,
                )
            else:
                loss_after, ngd_log = natural_gradient_step(
                    it=it,
                    model=controller.net,
                    x_batch=x_batch,
                    t_batch=t_batch,
                    a_batch=a_batch,
                    grads=grads,
                    max_kl=cfg.ngd.max_kl,
                    cg_iters=cg_iters,
                    damping=cfg.ngd.damping,
                    cg_tol=cfg.ngd.cg_tol,
                    cg_rel_tol=cfg.ngd.cg_rel_tol,
                    eps_step=cfg.ngd.max_kl,
                    accept_ratio=cfg.ngd.accept_ratio,
                    backtrack=cfg.ngd.ratio_backtrack,
                    max_backtracks=cfg.ngd.backtracks,
                    log_cg_residuals=False,
                )

        iter_time = time.perf_counter() - t0
        wall_clock += iter_time
        # ---- end timed region ----

        # L2 vs optimal on eval trajectories (untimed)
        with torch.no_grad():
            x_eval, optimal_controls = process.stochastic_trajectories(
                n_trajs=cfg.n_eval_trajs, ts=scheduler.ts, controller=oc, mode="eval"
            )
            l2_optimal = l2_gap_vs_optimal_controls(
                controller.net, x_eval, scheduler.ts, optimal_controls
            )
            optimal_cost_mean, _ = process.compute_cost(
                x_trajs=x_eval,
                ld=cfg.ld,
                normalized_ts=scheduler.normalized_ts,
                controls=optimal_controls,
            )

        log_dict = {
            "loss": loss.item(),
            "loss_after": loss_after,
            "grad_norm": grads.norm().item(),
            "costs/cost_mean": cost_mean.item(),
            "costs/cost_std": cost_std.item(),
            "costs/optimal_cost_mean": optimal_cost_mean.item(),
            "l2_loss": l2_optimal,
            "timing/iter_time_s": iter_time,
            "timing/wall_clock_s": wall_clock,
        }

        if ngd_log is not None:
            log_dict.update({
                "kl/pred_kl": ngd_log.pred_kl_undamped,
                "kl/meas_kl": ngd_log.meas_kl,
                "line_search/alpha_used": ngd_log.alpha_used,
                "line_search/accepted": float(ngd_log.accepted),
                "line_search/cg_iters_used": ngd_log.cg_iters_used,
            })

        wandb.log(log_dict, step=it)

        print(
            f"[{run_name}] it={it}/{cfg.niters} | loss={loss.item():.4f} | "
            f"cost={cost_mean.item():.4f} | l2={l2_optimal:.4f} | "
            f"iter_t={iter_time:.3f}s | wall={wall_clock:.1f}s"
        )

        # Monotonicity: L_fp on a fresh held-out batch (untimed)
        if (it % cfg.plot_every) == 0:
            with torch.no_grad():
                x_fp, _ = process.stochastic_trajectories(
                    n_trajs=cfg.n_eval_trajs, ts=scheduler.ts, controller=controller, mode="eval"
                )
                a_fp = adjoint_solve(process=process, x_traj=x_fp, scheduler=scheduler)
                x_fp_batch = x_fp.reshape(-1, cfg.dim)
                a_fp_batch = a_fp.reshape(-1, cfg.dim)
                t_fp_batch = (
                    scheduler.ts.clone()[:, None]
                    .expand(cfg.num_steps + 1, cfg.n_eval_trajs)
                    .reshape(-1, 1)
                )
                controller.net.eval()
                preds_fp = controller.net(x_fp_batch, t_fp_batch)
                L_fp = (preds_fp + a_fp_batch).square().mean().item()

            wandb.log({"monotonicity/L_fp": L_fp}, step=it)

            fig = plot_trajectories(
                x_trajs=x_traj.detach().cpu(),
                plot_title=f"controlled_{it}",
                fig_dir=os.path.join(cfg.fig_dir, run_name),
            )
            wandb.log({"trajectories": wandb.Image(fig)}, step=it)
            plt.close(fig)

    wandb.finish()


if __name__ == "__main__":
    main()
