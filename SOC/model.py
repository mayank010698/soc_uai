
import torch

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
        
        A = (self.coeff_A * torch.eye(dim)).to(device)
        P = (self.coeff_P * torch.eye(dim)).to(device)
        Q = (self.coeff_Q * torch.eye(dim)).to(device)
        noise0 = (self.ito_noise * torch.eye(dim)).to(device)
        
    def stochastic_trajectories(self,
                            n_trajs,
                            ts,
                            controller=None):
        
        """
        Simulate SDE : dx_t = Ax_t + \sigma(t)u(x_t,t)dt + \sigma(t)dB_t
        
        :param n_trajs: batch size
        :param ts: discrete time steps 
        :param controller: Description
        
        """
        
        K = len(ts)-1
        dt = (ts[1] - ts[0])/K
        x_init = self.init_mean + self.init_std * torch.randn(n_trajs,self.dim) 
        noises = torch.sqrt(dt)*torch.einsum("ij,tkj->tki",
                                            self.sigma,
                                            torch.randn(K,n_trajs,self.dim))


        x_trajs = []
        controls = []
        x0 = x_init #(B,d)
        x_trajs.append(x0)
        
        for i in range(K):
            if controller is not None:
                control = controller.control(x0,ts[i])
                controls.append(control)
                x0 = x0 + torch.einsum("ij,bj->bi",self.A,x0)*dt + torch.einsum("ij,bj->bi",self.sigma,control)*dt + noises[i]
            else:
                x0 = x0 + torch.einsum("ij,bj->bi",self.A,x0)*dt + noises[i]
            x_trajs.append(x0)
        
        x_trajs = torch.stack(x_trajs,dim=0) # (K+1,n_trajs,d)
        if controller is not None:
            controls = torch.stack(controls,dim=0)
            return x_trajs,controls 
        else:
            return x_trajs
        
    
    def compute_cost(self,x_trajs,ld,controls=None):
        """    
        :param x_trajs: (K,n_trajs,dim)
        :param P: (dim,dim)
        :param Q: (dim,dim)
        
        """
        state_cost = torch.einsum("tbi,ij,tbj->b", x_trajs, self.P, x_trajs)
        terminal_cost = torch.einsum("bi,ij,bj->b",x_trajs[-1],self.Q,x_trajs[-1])
        
        if controls is not None:
            control_cost = 0.5*ld*torch.einsum("tbi,tbi->b",controls,controls)
            return (state_cost + terminal_cost + control_cost).mean(), (state_cost + terminal_cost + control_cost).std()
        else:
            return (state_cost + terminal_cost).mean(), (state_cost + terminal_cost).std()
        
    def grad_f(self,x):
        return torch.einsum("ij,bj->bi", self.P + self.P.T, x)
        
    def grad_g(self,x_term):
        return torch.einsum("ij,bj->bi", self.Q + self.Q.T, x_term)
        

    