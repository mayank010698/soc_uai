import os
import math
import torch
from argparse import ArgumentParser
from matplotlib import pyplot as plt
from torchdiffeq import odeint
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
from SOC.controller import NeuralSDE, OU_Optimal_Control
from SOC.utils import  plot_trajectories, l2_gap_vs_optimal_controls, adjoint_solve

import wandb
from ngd import natural_gradient_step

from SOC.process import QuadraticOU
from SOC.scheduler import NoiseScheduler

import hydra
from omegaconf import DictConfig, OmegaConf


@hydra.main(version_base=None, config_path="configs/", config_name=None)
def main(cfg: DictConfig):

    wandb.init(
        mode = cfg.wandb.mode,
        project=   cfg.wandb.wandb_proj,
        name = cfg.wandb.run_name,
        config = OmegaConf.to_container(cfg)
    )

    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

 
    if cfg.process == 'quad_ou':
        process = QuadraticOU(coeff_A=cfg.coeffA,
                              coeff_P=cfg.coeffP,
                              coeff_Q=cfg.coeffQ,
                              init_mean=cfg.init_mean,
                              init_std=cfg.init_std,
                              sigma=cfg.sigma,
                              dim=cfg.dim,
                              device=device
                              )
    else:
        raise NotImplementedError
 

    scheduler = NoiseScheduler(K=cfg.num_steps,
                               device=device)
    
    
    controller = NeuralSDE(
        input_dim=cfg.dim,
        hidden_dim=cfg.neural.hidden_dim,
        num_layers=cfg.neural.num_layers,
        K = cfg.num_steps,
        device=device
    )
    
    oc = OU_Optimal_Control(
        ld=cfg.ld,
        process = process,
        ts=scheduler.ts
    )

    x_uncontrolled = process.stochastic_trajectories(cfg.ntrajs,
                                                     scheduler.ts,
                                                     controller=None,
                                                     mode='train')
    fig = plot_trajectories(x_trajs=x_uncontrolled.detach().cpu(), plot_title=f"uncontrolled", fig_dir=cfg.fig_dir)
            
    plt.close(fig)

    for it in range(cfg.niters):
        
        x_eval, optimal_controls = process.stochastic_trajectories(n_trajs=cfg.n_eval_trajs,
                                                                   ts = scheduler.ts,
                                                                   controller=oc,
                                                                   mode='eval')
        
        optimal_cost_mean, optimal_cost_std = process.compute_cost(x_trajs=x_eval,normalized_ts=scheduler.normalized_ts, ld=cfg.ld,controls=optimal_controls)
        
        print(f"Optimal Control Cost : {optimal_cost_mean.item()}({optimal_cost_std.item()})")
        
        x_traj, controls_it = process.stochastic_trajectories(n_trajs=cfg.ntrajs,
                                                    ts = scheduler.ts,
                                                    controller=controller)
        
        cost_mean, cost_std = process.compute_cost(x_trajs=x_traj, ld=cfg.ld, normalized_ts=scheduler.normalized_ts,controls=controls_it)

   
        l2_optimal = l2_gap_vs_optimal_controls(
            controller.net, x_eval, scheduler.ts, optimal_controls
        )


        a_traj = adjoint_solve(process=process,
                        x_traj=x_traj,
                        scheduler=scheduler)


        B = x_traj.shape[1]
        x_batch = x_traj.reshape(-1, cfg.dim)
        a_batch = a_traj.reshape(-1, cfg.dim)
        t_batch = scheduler.ts.clone()
        t_batch = t_batch[:, None].expand(cfg.num_steps + 1, B).reshape(-1, 1)

        controller.net.train()
        preds = controller.net(x_batch, t_batch)
        loss = (preds + a_batch).square().mean()

        controller.net.zero_grad(set_to_none=True)
        loss.backward()

        grads = torch.cat([p.grad.flatten().detach().clone() for p in controller.net.parameters()], dim=0)
        controller.net.zero_grad(set_to_none=True)


        loss_new, ngd_log = natural_gradient_step(
            it=it,
            model=controller.net,
            x_batch=x_batch,
            t_batch=t_batch,
            a_batch=a_batch,
            grads=grads,
            max_kl=cfg.ngd.max_kl,
            cg_iters=cfg.ngd.cg_iters,
            damping=cfg.ngd.damping,
            cg_tol=cfg.ngd.cg_tol,
            cg_rel_tol=cfg.ngd.cg_rel_tol,
            eps_step=cfg.ngd.max_kl,
            accept_ratio=cfg.ngd.accept_ratio,
            backtrack=cfg.ngd.ratio_backtrack,
            max_backtracks=cfg.ngd.backtracks,
            log_cg_residuals=True,
        )
        
        print("\n" + "=" * 60)
        print(f"Iteration {it}/{cfg.niters}")
        print("=" * 60)
        print(f"train loss (before): {loss.item():.6f} | (after) : {loss_new:.6f} |  cost: {cost_mean.item():.4f}({cost_std.item():.4f}) | ocost: {optimal_cost_mean.item():.4f}({optimal_cost_std.item():.4f}) |grad_norm: {grads.norm().item():.6e}")



        wandb.log({
                "loss ": loss,
                "grad_norm":grads.norm(),
                "l2_loss":l2_optimal,
                "costs/cost_mean":cost_mean,
                "costs/cost_std": cost_std,
                "kl/predkl":ngd_log.pred_kl_undamped,
                "kl/meas_kl":ngd_log.meas_kl,
                "cg_rel_resid":ngd_log.cg_rel_resid,
                "alpha_hist":ngd_log.alpha_used,
                "costs/optimal_cost_mean": optimal_cost_mean,
                "costs/optimal_cost_std": optimal_cost_std
                
        })
        # ---------- plotting ----------
        if (it % cfg.plot_every) == 0:
            fig = plot_trajectories(x_trajs=x_traj.detach().cpu(), plot_title=f"controlled_{it}", fig_dir=cfg.fig_dir)
            
            wandb.log({"trajectories": wandb.Image(fig)}, step=it)
            plt.close(fig)
            
if __name__ == "__main__":
    main()
