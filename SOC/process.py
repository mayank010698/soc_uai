
import torch
import math

class QuadraticOU:
    
    def __init__(self,
                 coeff_A,coeff_P,coeff_Q,init_mean, init_std, sigma, dim,device = 'cpu'):
        
        self.coeff_A = coeff_A
        self.coeff_P = coeff_P
        self.coeff_Q = coeff_Q
        self.init_mean = init_mean
        self.init_std = init_std
        self.sigma = sigma
        self.dim = dim
        self.device = device
        
        self.A = (self.coeff_A * torch.eye(dim)).to(device)
        self.P = (self.coeff_P * torch.eye(dim)).to(device)
        self.Q = (self.coeff_Q * torch.eye(dim)).to(device)
        self.noise0 = (self.sigma * torch.eye(dim)).to(device)
        
    def stochastic_trajectories(self,
                            n_trajs,
                            ts,
                            controller=None,mode='train'):
        
        """
        Simulate SDE : dx_t = Ax_t + \sigma(t)u(x_t,t)dt + \sigma(t)dB_t
        
        :param n_trajs: batch size
        :param ts: discrete time steps 
        :param controller: Description
        
        """
        
        K = len(ts)-1
        dt = (ts[1] - ts[0])/K
        if mode == 'train':
            x_init = self.init_mean + self.init_std * torch.randn(n_trajs,self.dim)
        else :
            x_init = self.init_mean + torch.zeros(n_trajs,self.dim)
        
        x_init = x_init.to(self.device)
        
        noises = torch.sqrt(dt)*torch.einsum("ij,tkj->tki",
                                            self.noise0,
                                            torch.randn(K,n_trajs,self.dim).to(self.device))
        noises = noises.to(self.device)


        x_trajs = []
        controls = []
        x0 = x_init #(B,d)
        x_trajs.append(x0)
        
        for i in range(K):
            if controller is not None :
                control = controller.control(x0,ts[i]).to(self.device)
                controls.append(control)
                x0 = x0 + torch.einsum("ij,bj->bi",self.A,x0)*dt + torch.einsum("ij,bj->bi",self.noise0,control)*dt + noises[i]
            else:
                x0 = x0 + torch.einsum("ij,bj->bi",self.A,x0)*dt + noises[i]
            x_trajs.append(x0)
        
        x_trajs = torch.stack(x_trajs,dim=0) # (K+1,n_trajs,d)
        if controller is not None:
            controls = torch.stack(controls,dim=0)
            return x_trajs,controls 
        else:
            return x_trajs
        
    
    def compute_cost(self,x_trajs,ld,normalized_ts,controls=None):
        """    
        :param x_trajs: (K,n_trajs,dim)
        :param P: (dim,dim)
        :param Q: (dim,dim)
        
        """
        import math
        dt = normalized_ts[1] - normalized_ts[0]
        state_cost = torch.einsum("tbi,ij,tbj->b", x_trajs[1:], self.P, x_trajs[1:])*dt
        terminal_cost = torch.einsum("bi,ij,bj->b",x_trajs[-1],self.Q,x_trajs[-1])
        
        if controls is not None:
            control_cost = 0.5*ld*torch.einsum("tbi,tbi->b",controls,controls)*dt
            return (state_cost + terminal_cost + control_cost).mean(), (state_cost + terminal_cost + control_cost).std()/math.sqrt(x_trajs.shape[1]-1)
        else:
            return (state_cost + terminal_cost).mean(), (state_cost + terminal_cost).std()/math.sqrt(x_trajs.shape[1]-1)
        
    def grad_f(self,x):
        return torch.einsum("ij,bj->bi", self.P + self.P.T, x)
        
    def grad_g(self,x_term):
        return torch.einsum("ij,bj->bi", self.Q + self.Q.T, x_term)
    
    
    def nabla_b(self,x):
        return self.A
        


class GMM:
    """
    Target density: mixture of Gaussians with given means/covs/weights.
    Reference density: N(init_mean, init_std^2 I) by default (you can change),
    and grad_g implements:  - (∇ log p_GMM - ∇ log p_ref)
    """

    def __init__(
        self,
        gmm_means,         # (M, d)
        gmm_covs,          # (M, d, d)  (SPD)
        mixing_weights,    # (M,)
        init_mean,         # (d,) or scalar
        init_std,          # scalar
        sigma,             # scalar diffusion scale
        dim,
        device="cpu",
        eps=1e-8
    ):
        self.device = device
        self.dim = dim
        self.sigma = float(sigma)
        self.init_std = float(init_std)
        self.eps = eps

        self.gmm_means = torch.as_tensor(gmm_means, device=device, dtype=torch.float32)  # (M,d)
        self.gmm_covs  = torch.as_tensor(gmm_covs,  device=device, dtype=torch.float32)  # (M,d,d)
        w = torch.as_tensor(mixing_weights, device=device, dtype=torch.float32)          # (M,)
        w = torch.clamp(w, min=0)
        self.mixing_weights = w / (w.sum() + eps)

        # init_mean can be scalar or vector
        init_mean = torch.as_tensor(init_mean, device=device, dtype=torch.float32)
        if init_mean.ndim == 0:
            init_mean = init_mean * torch.ones(dim, device=device)
        self.init_mean = init_mean  # (d,)

        # diffusion matrix σ I (so covariance per unit time is σ^2 I)
        self.noise0 = (self.sigma * torch.eye(dim, device=device))

        # Precompute per-component precision and logdet for stable responsibilities
        # cov_k must be SPD
        M = self.gmm_means.shape[0]
        eye = torch.eye(dim, device=device).expand(M, dim, dim)
        covs = self.gmm_covs + eps * eye
        self._chol = torch.linalg.cholesky(covs)  # (M,d,d)
        # logdet Σ = 2 * sum log diag(chol)
        self._logdet = 2.0 * torch.log(torch.diagonal(self._chol, dim1=-2, dim2=-1)).sum(-1)  # (M,)
        # precision Σ^{-1}
        self._prec = torch.cholesky_inverse(self._chol)  # (M,d,d)

        self._logw = torch.log(self.mixing_weights + eps)  # (M,)
        self._log_norm_const = -0.5 * (dim * math.log(2.0 * math.pi) + self._logdet)  # (M,)

    # -------------------------
    # SDE simulation
    # -------------------------
    @torch.no_grad()
    def stochastic_trajectories(self, n_trajs, ts, controller=None, mode="train"):
        """
        Simulate:  dx_t = σ u(x_t,t) dt + σ dB_t  with Euler-Maruyama
        Returns:
          x_trajs: (K+1, B, d)
          controls: (K, B, d) if controller provided
        """
        ts = torch.as_tensor(ts, device=self.device, dtype=torch.float32)
        K = ts.numel() - 1
        assert K >= 1

        # assume uniform grid; if not, use dt_i inside loop
        dt = (ts[1] - ts[0])/K

        x0 = self.init_mean.expand(n_trajs, self.dim).clone()

        # Brownian increments: sqrt(dt) * N(0,I), then multiply by σI => σ sqrt(dt) N
        noises = torch.sqrt(dt) * torch.randn(K, n_trajs, self.dim, device=self.device)
        noises = torch.einsum("ij,tbj->tbi", self.noise0, noises)  # (K,B,d)

        x_trajs = [x0]
        controls = []

        for i in range(K):
            if controller is not None:
                u = controller.control(x0, ts[i]).to(self.device)      # (B,d)
                controls.append(u)
                x0 = x0 + torch.einsum("ij,bj->bi", self.noise0, u) * dt + noises[i]
            else:
                x0 = x0 + noises[i]
            x_trajs.append(x0)

        x_trajs = torch.stack(x_trajs, dim=0)  # (K+1,B,d)
        if controller is not None:
            controls = torch.stack(controls, dim=0)  # (K,B,d)
            return x_trajs, controls
        return x_trajs

    # -------------------------
    # Target log-density + gradient
    # -------------------------
    def _log_prob_components(self, x):
        """
        x: (B,d)
        returns log ( w_k N_k(x) ) per component: (B,M)
        """
        # delta_{b,k,d} = x_b - mu_k
        delta = x[:, None, :] - self.gmm_means[None, :, :]  # (B,M,d)
        # mahal_{b,k} = (x-mu)^T Prec (x-mu)
        mahal = torch.einsum("bmd,mdn,bmn->bm", delta, self._prec, delta)  # (B,M)
        logN = self._log_norm_const[None, :] - 0.5 * mahal                # (B,M)
        return self._logw[None, :] + logN                                 # (B,M)

    def log_prob_gmm(self, x):
        """
        x: (B,d)
        returns log p_GMM(x): (B,)
        """
        log_terms = self._log_prob_components(x)  # (B,M)
        return torch.logsumexp(log_terms, dim=1)

    def grad_log_prob_gmm(self, x):
        """
        ∇ log p_GMM(x) = sum_k r_k * Σ_k^{-1} (μ_k - x)
        where r_k are responsibilities.
        x: (B,d)
        returns: (B,d)
        """
        log_terms = self._log_prob_components(x)           # (B,M)
        logp = torch.logsumexp(log_terms, dim=1, keepdim=True)  # (B,1)
        r = torch.exp(log_terms - logp)                    # (B,M)

        delta = self.gmm_means[None, :, :] - x[:, None, :]   # (B,M,d) = (μ - x)
        prec_delta = torch.einsum("mdn,bmn->bmd", self._prec, delta)  # (B,M,d)
        grad = torch.einsum("bm,bmd->bd", r, prec_delta)     # (B,d)
        return grad

    # -------------------------
    # Reference Gaussian log-density + gradient
    # -------------------------
    def grad_log_prob_ref(self, x, mean=None, cov_scale=None):
        """
        Reference: N(mean, cov_scale^2 I).
        Default mean=self.init_mean, cov_scale=self.sigma (so cov = sigma^2 I).
        ∇ log N(x; m, s^2 I) = -(x-m)/s^2
        """
        if mean is None:
            mean = self.init_mean
        if cov_scale is None:
            cov_scale = self.sigma
        s2 = (float(cov_scale) ** 2) + self.eps
        return -(x - mean[None, :]) / s2

    # -------------------------
    # Terminal cost gradient
    # -------------------------
    def grad_g(self, x_term, ref_mean=None, ref_cov_scale=None):
        """
        Implements:
          grad_g(x) = - (∇ log p_GMM(x) - ∇ log p_ref(x))
                    = -∇ log p_GMM(x) + ∇ log p_ref(x)
        x_term: (B,d)
        """
        x_term = x_term.to(self.device)
        return -self.grad_log_prob_gmm(x_term) + self.grad_log_prob_ref(
            x_term, mean=ref_mean, cov_scale=ref_cov_scale
        )

    def terminal_cost(self, x_term, ref_mean=None, ref_cov_scale=None):
        """
        One sensible choice consistent with grad_g: NLL
          g(x) = -log p_GMM(x) + log p_ref(x)   (up to additive constant)
        """
        x_term = x_term.to(self.device)
        # log p_ref for isotropic Gaussian:
        if ref_mean is None:
            ref_mean = self.init_mean
        if ref_cov_scale is None:
            ref_cov_scale = self.sigma
        s2 = (float(ref_cov_scale) ** 2) + self.eps
        d = self.dim
        quad = ((x_term - ref_mean[None, :]) ** 2).sum(dim=1) / s2
        log_pref = -0.5 * (d * math.log(2.0 * math.pi * s2) + quad)
        return -self.log_prob_gmm(x_term) + log_pref  # (B,)

    def compute_cost(self, x_trajs, ld, normalized_ts, controls=None):
        """
        Cost = E[ g(x_T) + (ld/2) ∫ ||u||^2 dt ]   (Euler approx)
        """
        normalized_ts = torch.as_tensor(normalized_ts, device=self.device, dtype=torch.float32)
        dt = normalized_ts[1] - normalized_ts[0]

        term = self.terminal_cost(x_trajs[-1])  # (B,)

        if controls is not None:
            # controls: (K,B,d)
            u2 = (controls ** 2).sum(dim=-1)          # (K,B)
            ctrl = 0.5 * float(ld) * u2.sum(dim=0) * dt  # (B,)
            total = term + ctrl
        else:
            total = term

        B = x_trajs.shape[1]
        return total.mean(), total.std(unbiased=True) / math.sqrt(max(B, 1))

    def nabla_b(self,x):
        return torch.zeros(x.shape[1],x.shape[1]).to(self.device)
    
    def grad_f(self,x):
        return torch.zeros_like(x)
        

    