"""Soft actor-critic with supervised initialization and auxiliary corrective targets."""

import argparse
import copy
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import provenance, sha256, write_json
from .core import GOAL, MAX_STEER, Parking, reference
from .guided import FEATURES, LIMIT, WIDTH, GuidedPolicy, corrected, observation
from .policies import RemotePi

BATCH = 128
GAMMA = 0.98
TAU = 0.005
ALPHA = 0.005


def teacher_target(core, nominal):
    """Used only to label training states. The deployed actor never queries the expert."""
    return np.clip((core.expert() - nominal) / LIMIT, -1, 1)


def synthetic_examples(rng, n):
    """Generate disturbed vehicle states, independent of recorded and held-out drives."""
    core = Parking()
    core.reset(0)
    paths = {side: reference(side) for side in (-1, 1)}
    x = np.empty((n, FEATURES), np.float32)
    y = np.empty((n, 2), np.float32)
    for i in range(n):
        core.side = int(rng.choice([-1, 1]))
        core.path = paths[core.side]
        k = int(rng.integers(2, len(core.path) if i % 4 else 16))
        core.state.q = core.path[k].copy() + rng.normal(0, [0.10, 0.10, 0.065])
        core.state.speed = rng.uniform(-1.1, 0)
        core.state.steer = rng.uniform(-MAX_STEER, MAX_STEER)
        # Vary both the nominal action and the mismatch between it and the correct maneuver.
        nominal = core.expert() + rng.normal(0, [0.42, 0.15])
        if rng.random() < 0.35:
            nominal[0] = rng.uniform(-1, 1)
        nominal = np.clip(nominal, [-1, -1], [1, 0]).astype(np.float32)
        x[i] = observation(core, nominal)
        y[i] = teacher_target(core, nominal)
    return torch.from_numpy(x), torch.from_numpy(y)


def backbone(inputs):
    return nn.Sequential(nn.Linear(inputs, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH), nn.ReLU())


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = backbone(FEATURES)
        self.mean = nn.Linear(WIDTH, 2)
        self.log_std = nn.Linear(WIDTH, 2)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, -3.0)

    def forward(self, x):
        return torch.tanh(self.mean(self.net(x)))

    def sample(self, x):
        hidden = self.net(x)
        mu = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(-5, -1.5)
        noise = torch.randn_like(mu)
        raw = mu + noise * log_std.exp()
        logp = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        # Stable log of the Jacobian of the tanh squashing transform.
        logp -= 2 * (math.log(2) - raw - F.softplus(-2 * raw))
        return raw.tanh(), logp.sum(-1), mu.tanh()

    def export(self, path):
        arrays = {}
        for i, layer in enumerate((self.net[0], self.net[2], self.mean)):
            arrays[f"sac.w{i}"] = layer.weight.detach().numpy()
            arrays[f"sac.b{i}"] = layer.bias.detach().numpy()
        np.savez_compressed(path, **arrays)


class GuidedSAC:
    def __init__(self, steps):
        self.actor = Actor()
        self.q = nn.ModuleList(
            [nn.Sequential(backbone(FEATURES + 2), nn.Linear(WIDTH, 1)) for _ in range(2)]
        )
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.policy_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=4e-4)
        self.buffer = [
            torch.empty((steps, *dims)) for dims in [(FEATURES,), (2,), (), (FEATURES,), (), (2,)]
        ]
        self.size = 0

    def initialize(self, rng, examples=32768, updates=3000):
        self.x, self.y = synthetic_examples(rng, examples)
        optimizer = torch.optim.Adam(self.actor.parameters(), lr=8e-4)
        for _ in range(updates):
            idx = torch.randint(examples, (256,))
            loss = F.mse_loss(self.actor(self.x[idx]), self.y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Supervised initialization complete, last batch MSE {loss.item():.5f}", flush=True)

    def store(self, *transition):
        for data, item in zip(self.buffer, transition, strict=True):
            data[self.size] = torch.as_tensor(item)
        self.size += 1

    def update(self):
        indices = torch.randint(self.size, (BATCH,))
        x, u, reward, nxt, done, labels = [v[indices] for v in self.buffer]
        with torch.no_grad():
            un, logp, _ = self.actor.sample(nxt)
            xn = torch.cat([nxt, un], -1)
            value = torch.minimum(self.target[0](xn), self.target[1](xn)).flatten()
            target = reward + GAMMA * (1 - done) * (value - ALPHA * logp)
        xu = torch.cat([x, u], -1)
        critic = sum(F.mse_loss(q(xu).flatten(), target) for q in self.q)
        self.q_opt.zero_grad()
        critic.backward()
        self.q_opt.step()

        self.q.requires_grad_(False)
        action, logp, mean = self.actor.sample(x)
        xa = torch.cat([x, action], -1)
        value = torch.minimum(self.q[0](xa), self.q[1](xa)).flatten()
        # Retain recovery coverage even when the current policy sees mostly easy states.
        ids = torch.randint(len(self.x), (BATCH // 2,))
        imitation = F.mse_loss(mean, labels) + 0.5 * F.mse_loss(self.actor(self.x[ids]), self.y[ids])
        actor = (ALPHA * logp - value).mean() + 8 * imitation
        self.policy_opt.zero_grad()
        actor.backward()
        self.policy_opt.step()
        self.q.requires_grad_(True)
        with torch.no_grad():
            for tq, q in zip(self.target.parameters(), self.q.parameters(), strict=True):
                tq.lerp_(q, TAU)
        losses = [v.item() for v in (critic, actor, imitation)]
        if not np.isfinite(losses).all():
            raise ValueError("Non-finite SAC update")
        return losses


def train(core, policy, learner, rng, steps, folder):
    seed = None
    updates = 0
    with (folder / "progress.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "step",
                "updates",
                "seed",
                "length",
                "success",
                "collision",
                "timeout",
                "return",
                "critic_loss",
                "actor_loss",
                "imitation_loss",
            ]
        )
        for step in range(1, steps + 1):
            if seed is None:
                seed = int(rng.integers(0, 100000))
                core.reset(seed)
                x = observation(core, policy(core))
                previous = np.linalg.norm(core.state.q[:2] - GOAL[:2])
                total = 0.0
            with torch.no_grad():
                residual = learner.actor.sample(torch.from_numpy(x))[0].numpy()
            teacher = teacher_target(core, x[7:9])
            _, info = core.step(corrected(x[7:9], residual))
            done = info["terminal"] or info["timeout"]
            nxt = np.zeros_like(x) if done else observation(core, policy(core))
            reward = (
                0.6 * (previous - info["distance_m"])
                - 0.01
                - 0.003 * float(residual @ residual)
                - 0.10 * info.get("safety_brake", False)
                - 0.025 * info.get("safety_slowdown", False)
                + 5 * info["success"]
                - 6 * info["collision"]
                - 2 * info["timeout"]
            )
            previous = info["distance_m"]
            total += reward
            learner.store(x, residual, reward, nxt, float(done), teacher)
            x = nxt
            losses = [0.0, 0.0, 0.0]
            if step >= BATCH:
                losses = learner.update()
                updates += 1
            if done or step == steps:
                print(
                    f"Step {step}/{steps}, seed {seed}, success={info['success']}, collision={info['collision']}",
                    flush=True,
                )
                writer.writerow(
                    [
                        step,
                        updates,
                        seed,
                        info["steps"],
                        info["success"],
                        info["collision"],
                        info["timeout"],
                        total,
                        *losses,
                    ]
                )
                stream.flush()
                seed = None
            if step % 2500 == 0 and step < steps:
                learner.actor.export(folder / f"partial_{step}.npz")
    path = folder / "residual.npz"
    learner.actor.export(path)
    actor = GuidedPolicy(policy, path)
    with torch.no_grad():
        for x in learner.x[:64]:
            np.testing.assert_allclose(actor.residual(x.numpy()), learner.actor(x).numpy(), atol=2e-6)
    return {"steps": steps, "updates": updates, "actor_sha256": sha256(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pi-port", type=int, default=8019)
    args = p.parse_args()
    if args.steps < BATCH or args.out.exists():
        p.error("Use at least 128 steps and a fresh output directory")
    from .carla_backend import CarlaParking

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    learner = GuidedSAC(args.steps)
    learner.initialize(rng)
    policy = RemotePi("127.0.0.1", args.pi_port)
    core = None
    try:
        args.out.mkdir(parents=True)
        meta = provenance(args)
        meta.update(policy_server=policy.metadata, scenario_seed_range=[0, 99999])
        core = CarlaParking("127.0.0.1", 2000)
        meta.update(train(core, policy, learner, rng, args.steps, args.out))
        write_json(args.out / "training_metadata.json", meta)
    finally:
        if core is not None:
            core.close()
        policy.close()


if __name__ == "__main__":
    main()
