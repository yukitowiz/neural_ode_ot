"""Model implementations and W0-W4 regularization variants.

W3 is deliberately named WFR-like. It is not a mathematically exact WFR model
unless the latent state is supplied with a justified nonnegative-measure meaning.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import UnivariateSpline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


class SplineModel:
    name='spline'
    def __init__(self,smoothing=None): self.smoothing=smoothing
    def fit(self,t,y):
        order=np.argsort(t); t=np.asarray(t)[order]; y=np.asarray(y)[order]
        tu,inv=np.unique(t,return_inverse=True); yu=np.zeros((len(tu),y.shape[1])); n=np.zeros(len(tu))
        for i,j in enumerate(inv): yu[j]+=y[i]; n[j]+=1
        yu/=n[:,None]; self.models=[]
        for g in range(y.shape[1]):
            s=self.smoothing if self.smoothing is not None else len(tu)*np.var(yu[:,g])*.1
            self.models.append(UnivariateSpline(tu,yu[:,g],k=min(3,len(tu)-1),s=s,ext=3))
        return self
    def predict(self,t,return_std=False):
        m=np.column_stack([f(t) for f in self.models]).astype('float32')
        return m,None


class MaternGPModel:
    name='matern_gp'
    def __init__(self,nu=1.5,n_restarts=0): self.nu=nu; self.n_restarts=n_restarts
    def fit(self,t,y):
        X=np.asarray(t)[:,None]; self.models=[]
        for g in range(y.shape[1]):
            k=ConstantKernel(1.0,(1e-2,1e2))*Matern(.15,(1e-3,2),nu=self.nu)+WhiteKernel(.05,(1e-5,2))
            self.models.append(GaussianProcessRegressor(kernel=k,normalize_y=True,n_restarts_optimizer=self.n_restarts,random_state=0).fit(X,y[:,g]))
        return self
    def predict(self,t,return_std=False):
        means=[]; stds=[]
        for m in self.models:
            a,b=m.predict(np.asarray(t)[:,None],return_std=True); means.append(a); stds.append(b)
        return np.column_stack(means).astype('float32'),np.column_stack(stds).astype('float32')


@dataclass
class NeuralODEConfig:
    latent_dim:int=12; hidden_dim:int=48; epochs:int=500; lr:float=2e-3; weight_decay:float=1e-5
    variant:str='W0'; lambda_velocity:float=0.; lambda_jacobian:float=0.; lambda_wfr:float=0.; lambda_acceleration:float=0.
    solver_steps:int=160; seed:int=0; device:str='cpu'


class NeuralODEModel:
    """Low-rank multi-output NODE for transcriptome-scale trajectories.

    Fixed-grid RK4 is used to keep the bundle self-contained. The model is fit
    to a selected gene panel; full 20k-gene use should exploit the project's
    existing decoder/data loader.
    """
    name='neural_ode'
    def __init__(self,cfg:NeuralODEConfig): self.cfg=cfg; self.name=f'node_{cfg.variant.lower()}'
    def _imports(self):
        import torch, torch.nn as nn
        return torch,nn
    def fit(self,t,y):
        torch,nn=self._imports(); torch.manual_seed(self.cfg.seed); dev=torch.device(self.cfg.device)
        t=np.asarray(t,dtype='float32'); y=np.asarray(y,dtype='float32'); order=np.argsort(t); t=t[order]; y=y[order]
        self.y_mean=y.mean(0); self.y_std=np.maximum(y.std(0),1e-3); yn=(y-self.y_mean)/self.y_std
        class VF(nn.Module):
            def __init__(self,d,h): super().__init__(); self.net=nn.Sequential(nn.Linear(d+1,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,d))
            def forward(self,z,tt): return self.net(torch.cat([z,tt.expand(z.shape[:-1]+(1,))],-1))
        self.vf=VF(self.cfg.latent_dim,self.cfg.hidden_dim).to(dev); self.z0=nn.Parameter(torch.zeros(self.cfg.latent_dim,device=dev)); self.dec=nn.Linear(self.cfg.latent_dim,y.shape[1]).to(dev)
        pars=list(self.vf.parameters())+[self.z0]+list(self.dec.parameters()); opt=torch.optim.Adam(pars,lr=self.cfg.lr,weight_decay=self.cfg.weight_decay)
        tt=torch.tensor(t,device=dev); yy=torch.tensor(yn,device=dev)
        for ep in range(self.cfg.epochs):
            opt.zero_grad(); z,vel=self._integrate(tt,torch,dev,track=True); pred=self.dec(z); loss=((pred-yy)**2).mean()
            if self.cfg.lambda_velocity: loss=loss+self.cfg.lambda_velocity*(vel**2).mean()
            if self.cfg.lambda_jacobian: loss=loss+self.cfg.lambda_jacobian*self._jacobian_penalty(z[::max(1,len(z)//12)],tt[::max(1,len(tt)//12)],torch)
            if self.cfg.lambda_wfr:
                mass=torch.nn.functional.softplus(z)+1e-4; growth=vel/mass
                loss=loss+self.cfg.lambda_wfr*((mass*vel**2).mean()+.25*(mass*growth**2).mean())
            if self.cfg.lambda_acceleration and len(vel)>2:
                dt=(tt[1:]-tt[:-1]).clamp_min(1e-4)[:,None]; acc=(vel[1:]-vel[:-1])/dt
                loss=loss+self.cfg.lambda_acceleration*(acc**2).mean()
            loss.backward(); opt.step()
        self._torch=torch; self._dev=dev; return self
    def _step(self,z,t,dt,torch):
        k1=self.vf(z,t); k2=self.vf(z+.5*dt*k1,t+.5*dt); k3=self.vf(z+.5*dt*k2,t+.5*dt); k4=self.vf(z+dt*k3,t+dt)
        return z+dt*(k1+2*k2+2*k3+k4)/6
    def _integrate(self,t,torch,dev,track=False):
        z=self.z0; zs=[]; vs=[]; last=torch.zeros((),device=dev)
        for ti in t:
            delta=ti-last; steps=max(1,int(np.ceil(abs(float(delta.detach().cpu()))*self.cfg.solver_steps))); dt=delta/steps
            for _ in range(steps): z=self._step(z,last,dt,torch); last=last+dt
            zs.append(z); vs.append(self.vf(z,ti))
        return torch.stack(zs),torch.stack(vs)
    def _jacobian_penalty(self,z,t,torch):
        vals=[]
        for zi,ti in zip(z,t):
            zi=zi.requires_grad_(True); out=self.vf(zi,ti); s=0
            for k in range(out.numel()): s=s+torch.autograd.grad(out[k],zi,retain_graph=True,create_graph=True)[0].pow(2).sum()
            vals.append(s)
        return torch.stack(vals).mean()
    def predict(self,t,return_std=False):
        torch=self._torch; tt=torch.tensor(np.asarray(t,dtype='float32'),device=self._dev); order=torch.argsort(tt)
        with torch.no_grad(): z,v=self._integrate(tt[order],torch,self._dev); p=self.dec(z).cpu().numpy()*self.y_std+self.y_mean
        out=np.empty_like(p); out[order.cpu().numpy()]=p
        return out.astype('float32'),None
    def diagnostics(self,t):
        torch=self._torch; tt=torch.tensor(np.sort(np.asarray(t,dtype='float32')),device=self._dev)
        z,v=self._integrate(tt,torch,self._dev); speed=float((v**2).sum(1).sqrt().mean().detach().cpu())
        jp=float(self._jacobian_penalty(z[::max(1,len(z)//20)],tt[::max(1,len(tt)//20)],torch).detach().cpu())
        return {'mean_velocity_norm':speed,'jacobian_frobenius_sq':jp}


def node_config_for_variant(variant,**kw):
    base=dict(variant=variant)
    if variant=='W1': base.update(lambda_velocity=1e-3)
    elif variant=='W2': base.update(lambda_jacobian=1e-4)
    elif variant=='W3': base.update(lambda_wfr=1e-3)
    elif variant=='W4': base.update(lambda_wfr=1e-3,lambda_acceleration=1e-4)
    base.update(kw); return NeuralODEConfig(**base)
