import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import time
import torch
from matplotlib import pyplot as plt

from SOC.controller import NeuralSDE
from SOC.utils import (
    make_toy_gmm, plot_trajectories, adjoint_solve_terminal,
    eval_sample_quality, save_plot_snapshot,
    plot_trajectories_with_terminal_hist, plot_gmm_with_samples,
)
from SOC.process import GMM
from SOC.scheduler import NoiseScheduler
from ngd import natural_gradient_step

import wandb
import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="./configs/", config_name=None)
def main(cfg: DictConfig):
    method = cfg.method          # "adam" or "ngd"
    cg_iters = cfg.ngd.cg_iters  # only used when method == "ngd"
    run_name = f"{method}_cg{cg_iters}" if method == "ngd" else "adam"

    wandb.init(
        mode=cfg.wandb.mode,
        project=cfg.wandb.wandb_proj,
        name=run_name,
        config=OmegaConf.to_container(cfg, resolve=True),
    )

    torch.manual_seed(cfg.seed)
    device = f"cuda:{cfg.gpu_id}" if torch.cuda.is_available() else "cpu"

    gmm_means, gmm_covs, weights = make_toy_gmm(
        dim=cfg.dim,
        n_components=cfg.n_components,
        separation=cfg.separation,
        cov_scale=cfg.cov_scale,
        anisotropy=cfg.anisotropy,
        low_rank=None,
        weight_concentration=cfg.weight_concentration,
        seed=0,
    )
    gmm_means = gmm_means.to(device)
    gmm_covs = gmm_covs.to(device)
    weights = weights.to(device)

    process = GMM(
        gmm_means=gmm_means,
        gmm_covs=gmm_covs,
        mixing_weights=weights,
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

    if method == "adam":
        optimizer = torch.optim.Adam(
            params=controller.net.parameters(), lr=cfg.adam.lr
        )

    wall_clock = 0.0  # cumulative seconds spent in the update step

    for it in range(cfg.niters):
        # ---- timed region: trajectory sim + adjoint + optimizer step ----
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

        a_traj = adjoint_solve_terminal(
            process=process, x_traj=x_traj, scheduler=scheduler
        )

        B = x_traj.shape[1]
        x_batch = x_traj.reshape(-1, cfg.dim)
        a_batch = a_traj.reshape(-1, cfg.dim)
        t_batch = scheduler.ts.clone()[:, None].expand(cfg.num_steps + 1, B).reshape(-1, 1)

        controller.net.train()
        preds = controller.net(x_batch, t_batch)

        if method == "adam":
            loss = (preds + a_batch / cfg.ld).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grads = torch.cat(
                [p.grad.flatten().detach().clone() for p in controller.net.parameters()], dim=0
            )
            optimizer.step()
            loss_after = loss.item()
        else:
            loss = (preds + a_batch).square().mean()
            controller.net.zero_grad(set_to_none=True)
            loss.backward()
            grads = torch.cat(
                [p.grad.flatten().detach().clone() for p in controller.net.parameters()], dim=0
            )
            controller.net.zero_grad(set_to_none=True)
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

        log_dict = {
            "loss": loss.item(),
            "loss_after": loss_after,
            "grad_norm": grads.norm().item(),
            "costs/cost_mean": cost_mean.item(),
            "costs/cost_std": cost_std.item(),
            "timing/iter_time_s": iter_time,
            "timing/wall_clock_s": wall_clock,
        }
        if method == "ngd":
            log_dict.update({
                "kl/pred_kl": ngd_log.pred_kl_undamped,
                "kl/meas_kl": ngd_log.meas_kl,
                "alpha_used": ngd_log.alpha_used,
            })

        wandb.log(log_dict, step=it)

        print(
            f"[{run_name}] it={it}/{cfg.niters} | "
            f"loss={loss.item():.4f} | cost={cost_mean.item():.4f} | "
            f"iter_t={iter_time:.3f}s | wall={wall_clock:.1f}s"
        )

        if (it % cfg.plot_every) == 0:
            with torch.no_grad():
                x_eval_traj, _ = process.stochastic_trajectories(
                    n_trajs=cfg.n_eval_trajs,
                    ts=scheduler.ts,
                    controller=controller,
                    mode="eval",
                )
                x_term = x_eval_traj[-1]
                sample_metrics = eval_sample_quality(
                    x_term.detach(), gmm_means, gmm_covs, weights,
                    n_ref=cfg.n_eval_trajs, device=device,
                )

            snap_path = os.path.join(cfg.fig_dir, run_name, "snapshots", f"it_{it:06d}.pt")
            save_plot_snapshot(
                snap_path,
                it=it,
                seed=cfg.seed,
                dim=cfg.dim,
                ts=scheduler.ts,
                x_eval_traj=x_eval_traj,
                x_term=x_eval_traj[-1],
                gmm_means=gmm_means,
                gmm_covs=gmm_covs,
                weights=weights,
            )
            wandb.log(sample_metrics, step=it)

            fig = plot_gmm_with_samples(
                x_trajs=x_eval_traj.detach(),
                gmm_means=gmm_means,
                gmm_covs=gmm_covs,
                gmm_weights=weights,
                dims=(0, 1),
                which="terminal",
                plot_title=f"Contour_{it}",
                fig_dir=os.path.join(cfg.fig_dir, run_name),
            )
            wandb.log({"contour": wandb.Image(fig)}, step=it)
            plt.close(fig)

    wandb.finish()


if __name__ == "__main__":
    main()
