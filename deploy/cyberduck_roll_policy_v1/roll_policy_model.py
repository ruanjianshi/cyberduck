import torch, math

class RollTrainedPolicy(torch.nn.Module):
    """Closed-loop neural forward-roll policy.

    Input: 59-D policy observation (CyberDuck contract, with last_action slots
    unused/zero and slots 46:59 carrying the 13-D hat phase command).
    The network has a learned linear state-feedback branch and a Fourier-
    encoded time-conditioned MLP branch; both weights are trained from data.
    """
    def __init__(self, K=48, hidden=(512,256,128)):
        super().__init__()
        self.K=K
        self.register_buffer('centers', torch.linspace(0.0,1.0,13))
        self.register_buffer('W', torch.zeros(14,32))
        self.time_mlp=torch.nn.Sequential(
            torch.nn.Linear(1+2*K,hidden[0]), torch.nn.ELU(),
            torch.nn.Linear(hidden[0],hidden[1]), torch.nn.ELU(),
            torch.nn.Linear(hidden[1],hidden[2]), torch.nn.ELU(),
            torch.nn.Linear(hidden[2],14))
    def phase(self, obs):
        # hat features are a convex piecewise-linear basis of u; this linear
        # readout recovers u exactly without an external clock.
        return (obs[:,46:59]*self.centers[None,:]).sum(1).clamp(0.0,1.0)
    def fourier(self, u):
        feats=[u]
        for k in range(1,self.K+1):
            ang=2.0*math.pi*k*u
            feats.append(torch.sin(ang)); feats.append(torch.cos(ang))
        return torch.stack(feats,1)
    def forward(self, obs):
        a=obs[:,:32]@self.W.t() + self.time_mlp(self.fourier(self.phase(obs)))
        return a.clamp(-6.0,6.0)
