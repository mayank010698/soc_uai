import torch

class NoiseScheduler:
    """
    Handles mapping between:
        discrete step k ∈ {0,...,K}
        time t ∈ [0, K]
        normalized time τ ∈ [0,1]
    """

    def __init__(self, K: int, device="cpu"):
        self.K = K
        self.device = device

        # canonical timeline
        self.ts = torch.linspace(0.0, float(K), K + 1, device=device)
        self.normalized_ts = self.ts / K  # in [0,1]


    def step_to_time(self, k):
        """k → t"""
        return k * 1.0

    def time_to_step(self, t):
        """t → k (nearest integer index)"""
        return torch.clamp(torch.round(t).long(), 0, self.K)

    def normalize_time(self, t):
        """t ∈ [0,K] → τ ∈ [0,1]"""
        return t / self.K

    def unnormalize_time(self, tau):
        """τ ∈ [0,1] → t ∈ [0,K]"""
        return tau * self.K

    def step_to_normalized(self, k):
        """k → τ"""
        return k / self.K

    def normalized_to_step(self, tau):
        """τ → k"""
        return torch.clamp(torch.round(tau * self.K).long(), 0, self.K)

    # ---------------------------------------------------
    # batching helpers (important for NN input)
    # ---------------------------------------------------

    def expand_time(self, tau, batch):
        """
        Converts scalar or [T] time → [T*B,1]
        This fixes your earlier expand/reshape bugs.
        """
        tau = torch.as_tensor(tau, device=self.device, dtype=self.dtype)

        if tau.ndim == 0:
            tau = tau[None]

        T = tau.shape[0]
        tau = tau[:, None].expand(T, batch).reshape(T * batch, 1)
        return tau

    # ---------------------------------------------------
    # common diffusion style call
    # ---------------------------------------------------

    def __call__(self, k=None, tau=None):
        """
        Convenience:
        scheduler(k=10) → τ
        scheduler(tau=0.3) → k
        """
        if k is not None:
            return self.step_to_normalized(torch.as_tensor(k, device=self.device, dtype=self.dtype))
        if tau is not None:
            return self.normalized_to_step(torch.as_tensor(tau, device=self.device, dtype=self.dtype))
        raise ValueError("Provide either k or tau")
