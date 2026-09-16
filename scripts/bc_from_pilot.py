"""Behaviour-clone the learning-free pilot into an rsl_rl PPO checkpoint.

Input: one or more `eval_pilot.py --bc_dump` captures (policy observation, critic observation, and the raw action the
pilot sent, per live drone). Output: a checkpoint `train.py --checkpoint X --weights-only` loads:
  - actor (same 4x512 ReLU topology as the template) trained by MSE on the pilot's actions;
  - actor_obs_normalizer set to the capture's statistics (rsl_rl: (x - mean) / (std + 0.01));
  - log_std set to --std;
  - critic and critic_obs_normalizer copied from the template (PPO re-fits the value function).
Training observations get Gaussian noise on gravity / body rates / velocity (--obs_noise, the training task's sensor
noise) so the clone is not brittle to it.

    python scripts/bc_from_pilot.py --data a.npz b.npz --template checkpoints/local/robust_comp_last.pt \
        --out checkpoints/local/cm_bc.pt
"""
import argparse
import json
import math

import numpy as np
import torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--template", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--std", type=float, default=0.1)
ap.add_argument("--obs_noise", type=str, default="0.05,0.3,0.8", help="std on gravity(3), body rates(3), velocity(3)")
ap.add_argument("--noise_scale", type=float, default=0.5, help="fraction of --obs_noise applied during cloning")
ap.add_argument("--completed_only", action="store_true", help="only samples from drones that finished the course")
ap.add_argument("--val_frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

obs, act, crit = [], [], []
for spec in a.data:
    path, _, rep = spec.partition("@")       # path@k weights a capture k times (DAgger rounds are small)
    d = np.load(path)
    m = d["completed"] if a.completed_only else np.ones(len(d["obs"]), bool)
    for _ in range(int(rep or 1)):
        obs.append(d["obs"][m]); act.append(d["act"][m]); crit.append(d["critic"][m])
    print(f"{path} x{int(rep or 1)}: {int(m.sum())} / {len(m)} samples")
obs = torch.as_tensor(np.concatenate(obs), device=dev)
act = torch.as_tensor(np.concatenate(act), device=dev)
clipped = (act.abs() > 3.0).any(1).float().mean()
act = act.clamp(-3.0, 3.0)      # an inverted squash near a command limit is large; keep the regression bounded
n, D = obs.shape
print(f"targets clipped to +-3 in {100 * float(clipped):.2f}% of samples")
print(f"{n} samples, obs {D}, act {act.shape[1]}; action mean {act.mean(0).cpu().numpy().round(3)} std {act.std(0).cpu().numpy().round(3)}")

ck = torch.load(a.template, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]
fresh_critic = sd["actor.0.weight"].shape[1] != D
if fresh_critic:
    # rsl_rl feeds the critic [policy, critic] (obs_groups), so its input width follows the actor's
    crit_np = np.concatenate(crit)
    C = D + crit_np.shape[1]
    print(f"template actor takes {sd['actor.0.weight'].shape[1]} inputs, the data {D}: fresh actor and a fresh {C}-input critic")
layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight")})
dims = [D] + [int(sd[f"actor.{i}.weight"].shape[0]) for i in layers]
mods = []
for i in range(len(dims) - 1):
    mods.append(nn.Linear(dims[i], dims[i + 1]))
    if i < len(dims) - 2:
        mods.append(nn.ReLU())
actor = nn.Sequential(*mods).to(dev)
assert [int(k) for k in range(0, len(mods), 2)] == layers, (layers, len(mods))

mean = obs.mean(0, keepdim=True)
var = obs.var(0, keepdim=True)
std = var.sqrt()
noise = torch.zeros(D, device=dev)
ns = [float(x) for x in a.obs_noise.split(",")]
for j, s in enumerate(ns):
    noise[3 * j:3 * j + 3] = s * a.noise_scale

perm = torch.randperm(n, device=dev)
nv = int(n * a.val_frac)
val, tr = perm[:nv], perm[nv:]
opt = torch.optim.Adam(actor.parameters(), lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)


def norm(x):
    return (x - mean) / (std + 1e-2)


for ep in range(a.epochs):
    actor.train()
    idx = tr[torch.randperm(len(tr), device=dev)]
    tot = 0.0
    for b in range(0, len(idx), a.batch):
        j = idx[b:b + a.batch]
        x = obs[j] + noise * torch.randn(len(j), D, device=dev)
        loss = ((actor(norm(x)) - act[j]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        tot += float(loss) * len(j)
    sched.step()
    actor.eval()
    with torch.no_grad():
        err = torch.cat([(actor(norm(obs[val[b:b + 65536]])) - act[val[b:b + 65536]]) ** 2 for b in range(0, nv, 65536)])
    if ep % 5 == 0 or ep == a.epochs - 1:
        print(f"epoch {ep:3d} train mse {tot / len(tr):.5f} val mse {err.mean():.5f} per-dim {err.mean(0).cpu().numpy().round(5)}")

new = dict(sd)
for i, k in enumerate(range(0, len(mods), 2)):
    new[f"actor.{k}.weight"] = actor[k].weight.detach().cpu().clone()
    new[f"actor.{k}.bias"] = actor[k].bias.detach().cpu().clone()
new["actor_obs_normalizer._mean"] = mean.cpu().clone()
new["actor_obs_normalizer._var"] = var.cpu().clone()
new["actor_obs_normalizer._std"] = std.cpu().clone()
new["actor_obs_normalizer.count"] = torch.tensor(n, dtype=torch.long)
new["log_std"] = torch.full_like(sd["log_std"], math.log(a.std))
if fresh_critic:
    ck_layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("critic.") and k.endswith(".weight")})
    cdims = [C] + [int(sd[f"critic.{i}.weight"].shape[0]) for i in ck_layers]
    for i, k in enumerate(ck_layers):
        lin = nn.Linear(cdims[i], cdims[i + 1])
        new[f"critic.{k}.weight"] = lin.weight.detach().clone()
        new[f"critic.{k}.bias"] = lin.bias.detach().clone()
    cin = np.concatenate([obs.cpu().numpy()[:len(crit_np)], crit_np], 1) if len(crit_np) == n else None
    cin = torch.as_tensor(cin) if cin is not None else torch.zeros(1, C)
    new["critic_obs_normalizer._mean"] = cin.mean(0, keepdim=True).float()
    new["critic_obs_normalizer._var"] = cin.var(0, keepdim=True).float() if len(cin) > 1 else torch.ones(1, C)
    new["critic_obs_normalizer._std"] = new["critic_obs_normalizer._var"].sqrt()
    new["critic_obs_normalizer.count"] = torch.tensor(len(cin), dtype=torch.long)
out = {"model_state_dict": new, "optimizer_state_dict": ck.get("optimizer_state_dict"), "iter": 0,
       "infos": {"bc_from_pilot": {"data": a.data, "samples": n, "template": a.template, "std": a.std}}}
torch.save(out, a.out)
print(f"wrote {a.out}")
