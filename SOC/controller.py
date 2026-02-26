import torch
from torchdiffeq import odeint
from abc import ABC

import torch.nn as nn


class Control(ABC):
    def __init__(self,**kwargs):
        pass
    
    def control(self,x,t):
        pass
    

class OU_Optimal_Control(Control):
    
    def __init__(self,ld,process,ts):
        self.dim = process.dim
        self.A = process.A
        self.P = process.P
        self.Q = process.Q
        self.noise0 = process.noise0
        self.ts = ts
        self.K = len(ts)-1
        self.ld = ld
        self.normalized_ts = self.ts/self.K
        self.Fs = self._riccati_solve(self.A, 
                                        self.P,
                                        self.Q,
                                        self.normalized_ts)
        
        self.Fs_dict = {}
        for t,c in zip(self.ts,self.Fs):
            self.Fs_dict[t.item()] = c
        
        
    def control(self,x,t):
        # F (d, d) ; X_traj : (B, d)  
        F = self.Fs_dict[t.item()]
        Fx = torch.einsum("ij,bj->bi", F, x)
        control_term = -2 *self.ld*torch.einsum("bi,ji->bj", Fx, self.noise0)
        return control_term
    
    def _riccati_solve(self,A, P, Q, normalized_ts):
        Sigma = self.noise0@self.noise0.T

        def f(t, F):
            return -(A.T @ F + F @ A - 2*F @ Sigma @ F + P)

        F0 = Q

        ts_rev = torch.flip(normalized_ts, dims=[0])

        Fs_rev = odeint(f, F0, ts_rev)  
        Fs = torch.flip(Fs_rev, dims=[0])
        return Fs
    
    
    
class NeuralSDE(Control):
    def __init__(self,
                 input_dim,
                 hidden_dim,
                 num_layers,
                 K,
                 device):
    
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.device = device
        self.K = K
        
        # self.net = FCN(input_dim = self.input_dim,
        #                hidden_dims = self.hidden_dim,
        #                num_layers = self.num_layers,
        #                device=self.device)
        self.net = FullyConnectedUNet(dim = self.input_dim,K=self.K,device=self.device)
        self.net = self.net.to(device)
    
    def control(self,x,t):
        #net handles normalization
        return self.net.control(x,t)
    

class FullyConnectedUNet(torch.nn.Module):
    def __init__(self, dim=2, hdims=[256, 128, 64], scaling_factor=1.0,K=50, device='cpu'):
        super().__init__()
        self.K = K
        def initialize_weights(layer, scaling_factor):
            for m in layer:
                if isinstance(m, nn.Linear):
                    m.weight.data *= scaling_factor
                    m.bias.data *= scaling_factor

        self.down_0 = nn.Sequential(nn.Linear(dim + 1, hdims[0]), nn.ReLU())
        self.down_1 = nn.Sequential(nn.Linear(hdims[0], hdims[1]), nn.ReLU())
        self.down_2 = nn.Sequential(nn.Linear(hdims[1], hdims[2]), nn.ReLU())
        initialize_weights(self.down_0, scaling_factor)
        initialize_weights(self.down_1, scaling_factor)
        initialize_weights(self.down_2, scaling_factor)

        self.res_0 = nn.Sequential(nn.Linear(dim + 1, dim))
        self.res_1 = nn.Sequential(nn.Linear(hdims[0], hdims[0]))
        self.res_2 = nn.Sequential(nn.Linear(hdims[1], hdims[1]))
        initialize_weights(self.res_0, scaling_factor)
        initialize_weights(self.res_1, scaling_factor)
        initialize_weights(self.res_2, scaling_factor)

        self.up_2 = nn.Sequential(nn.Linear(hdims[2], hdims[1]), nn.ReLU())
        self.up_1 = nn.Sequential(nn.Linear(hdims[1], hdims[0]), nn.ReLU())
        self.up_0 = nn.Sequential(nn.Linear(hdims[0], dim), nn.ReLU())
        initialize_weights(self.up_0, scaling_factor)
        initialize_weights(self.up_1, scaling_factor)
        initialize_weights(self.up_2, scaling_factor)
        self.device = device

    def forward(self, x_batch, t_batch):
        t_batch = t_batch/self.K
        x = torch.cat([t_batch, x_batch], dim=1)
        residual0 = x
        residual1 = self.down_0(x)
        residual2 = self.down_1(residual1)
        residual3 = self.down_2(residual2)

        out2 = self.up_2(residual3) + self.res_2(residual2)
        out1 = self.up_1(out2) + self.res_1(residual1)
        out0 = self.up_0(out1) + self.res_0(residual0)
        return -out0
    
    def control(self,x,t):
        with torch.no_grad():
            B = x.shape[0]
            ts_batch = t.repeat([B,1])
            ts_batch = ts_batch.to(self.device)
            assert x.shape[0] == ts_batch.shape[0]
            o = self.forward(x,ts_batch)
            
            return o
    
    
class FCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dims,num_layers,device):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_layers = num_layers
        self.ip_layer = torch.nn.Linear(input_dim + 1,hidden_dims)
        self.layers = [torch.nn.Linear(hidden_dims,hidden_dims) for i in range(self.num_layers - 1)]
        self.layers = torch.nn.ModuleList(self.layers)
        self.output_layer = torch.nn.Linear(hidden_dims,input_dim)
        self.device = device
        
    def control(self,x,t):
        with torch.no_grad():
            B = x.shape[0]
            ts_batch = t.repeat([B,1])
            ts_batch = ts_batch.to(self.device)
            assert x.shape[0] == ts_batch.shape[0]
            o = torch.cat([x,ts_batch],dim = 1).to(self.device)
            o = self.ip_layer(o)
            for layer in self.layers:
                o = layer(o)
                o = torch.relu(o)
                
            o = self.output_layer(o)
            
            return o
    
    def forward(self,x_batch,t_batch):
            o = torch.cat([x_batch,t_batch],dim = 1)
            o = self.ip_layer(o)
            for layer in self.layers:
                o = layer(o)
                o = torch.relu(o)
                
            o = self.output_layer(o)
            
            return o
        
        