"""CPU TorchScript CEM MPC with equal sampling budget for frozen dynamics models."""

import time
from typing import Tuple

import numpy as np
import torch
from scipy.linalg import expm
from torch import Tensor, nn


class RolloutCost(nn.Module):
    def __init__(self, model, settings, control_dt):
        super().__init__()
        self.model = model
        self.horizon = int(settings["horizon"])
        self.substeps = int(settings["rk4_substeps"])
        self.dt = float(control_dt/self.substeps)
        self.wq = float(settings["position_weight"])
        self.wv = float(settings["velocity_weight"])
        self.wu = float(settings["torque_weight"])
        self.terminal_multiplier = float(settings["terminal_multiplier"])

    def derivative(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.cat((state[:, 2:], self.model(state, action)), dim=-1)

    def forward(self, initial: Tensor, actions: Tensor, reference: Tensor) -> Tensor:
        state = initial.unsqueeze(0).expand(actions.size(0), 4)
        total = torch.zeros(actions.size(0), dtype=initial.dtype, device=initial.device)
        alive = torch.ones(actions.size(0), dtype=torch.bool, device=initial.device)
        for k in range(self.horizon):
            action = actions[:, k, :]
            for _ in range(self.substeps):
                k1 = self.derivative(state, action)
                k2 = self.derivative(state+self.dt*0.5*k1, action)
                k3 = self.derivative(state+self.dt*0.5*k2, action)
                k4 = self.derivative(state+self.dt*k3, action)
                state = state+self.dt/6.0*(k1+2.0*k2+2.0*k3+k4)
            alive = alive & torch.isfinite(state).all(dim=1) & (state.abs().amax(dim=1) < 1000.0)
            state = torch.where(alive.unsqueeze(1), state, torch.zeros_like(state))
            error = state-reference[k]
            tracking = self.wq*error[:, :2].square().sum(dim=1)
            tracking = tracking+self.wv*error[:, 2:].square().sum(dim=1)
            if k == self.horizon-1:
                tracking = tracking*self.terminal_multiplier
            total = total+tracking+self.wu*action.square().sum(dim=1)
        return torch.where(alive & torch.isfinite(total), total, torch.full_like(total, 1e12))


class CEMSolver(nn.Module):
    def __init__(self, cost, settings):
        super().__init__()
        self.cost = cost
        self.iterations = int(settings["iterations"])
        self.elites = int(settings["elites"])
        self.initial_std = float(settings["initial_std"])
        self.minimum_std = float(settings["minimum_std"])
        self.smoothing = float(settings["smoothing"])
        self.limit = float(settings["torque_limit"])

    def forward(self, state: Tensor, mean: Tensor, proposal: Tensor,
                reference: Tensor, noise: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        std = torch.full_like(mean, self.initial_std)
        best = mean.clone()
        best_cost = torch.tensor(1e30, dtype=state.dtype, device=state.device)
        invalid = torch.zeros((), dtype=torch.int64, device=state.device)
        for iteration in range(self.iterations):
            candidates = torch.clamp(mean.unsqueeze(0)+std.unsqueeze(0)*noise[iteration],
                                     -self.limit, self.limit)
            candidates[0] = mean
            candidates[1] = best
            candidates[2] = proposal
            candidates[3] = torch.zeros_like(mean)
            costs = self.cost(state, candidates, reference)
            invalid = invalid+(costs >= 1e11).sum()
            values, indices = torch.topk(costs, self.elites, largest=False, sorted=True)
            elite = candidates[indices]
            if values[0] < best_cost:
                best_cost = values[0]
                best = candidates[indices[0]].clone()
            new_mean = elite.mean(dim=0)
            new_std = (elite-new_mean.unsqueeze(0)).square().mean(dim=0).sqrt()
            mean = self.smoothing*mean+(1.0-self.smoothing)*new_mean
            std = torch.clamp(self.smoothing*std+(1.0-self.smoothing)*new_std,
                              min=self.minimum_std)
        return best, best_cost, invalid


class CEMMPC:
    def __init__(self, model, settings, control_dt=0.02):
        self.settings = dict(settings)
        self.horizon = int(settings["horizon"])
        self.candidates = int(settings["candidates"])
        if (self.horizon < 1 or settings["rk4_substeps"] < 1 or self.candidates < 4
                or not 1 <= settings["elites"] <= self.candidates
                or settings["iterations"] < 1 or not 2 <= settings["noise_knots"] <= self.horizon
                or settings["torque_limit"] <= 0):
            raise ValueError("Invalid CEM dimensions, integration or action limits")
        if any(p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("This controller uses CPU inference")
        model = model.eval().float().cpu()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        example = (torch.zeros(self.candidates, 4), torch.zeros(self.candidates, 2))
        with torch.no_grad():
            traced = torch.jit.trace(model, example)
        self.solver = torch.jit.freeze(torch.jit.script(
            CEMSolver(RolloutCost(traced, settings, control_dt), settings).eval()))
        self.kp = torch.tensor(settings["proposal_kp"], dtype=torch.float32)
        self.kd = torch.tensor(settings["proposal_kd"], dtype=torch.float32)
        knots = np.linspace(0, self.horizon-1, settings["noise_knots"])
        interpolation = np.column_stack([
            np.interp(np.arange(self.horizon), knots, np.eye(len(knots))[i])
            for i in range(len(knots))])
        self.interpolation = torch.tensor(interpolation, dtype=torch.float32)
        self.reset(0)

    def reset(self, seed):
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.mean = torch.zeros(self.horizon, 2)

    @torch.inference_mode()
    def act(self, state, reference):
        started = time.perf_counter()
        state = torch.as_tensor(state, dtype=torch.float32).clone()
        reference = torch.as_tensor(reference, dtype=torch.float32).clone()
        if state.shape != (4,) or reference.shape != (self.horizon, 4):
            raise ValueError("Expected state (4,) and future reference (horizon,4)")
        if not torch.isfinite(state).all() or not torch.isfinite(reference).all():
            raise ValueError("State and reference must be finite")
        proposal = torch.clamp(self.kp*(reference[:, :2]-state[:2])
                               + self.kd*(reference[:, 2:]-state[2:]),
                               -self.settings["torque_limit"], self.settings["torque_limit"])
        raw = torch.randn(self.settings["iterations"], self.candidates,
                          self.settings["noise_knots"], 2, generator=self.generator)
        noise = torch.matmul(raw.transpose(-1, -2), self.interpolation.T).transpose(-1, -2)
        plan, cost, invalid = self.solver(state, self.mean, proposal, reference, noise)
        fallback = not bool(torch.isfinite(cost)) or float(cost) >= 1e11
        if fallback:
            plan = proposal
        self.mean = torch.cat((plan[1:], plan[-1:]), dim=0).clone()
        action = plan[0].numpy().copy()
        return action, {"latency_ms": (time.perf_counter()-started)*1000,
                        "predicted_cost": float(cost), "invalid_candidates": int(invalid),
                        "fallback": fallback}

    def warmup(self):
        started = time.perf_counter()
        for _ in range(3):
            self.act(np.zeros(4), np.zeros((self.horizon, 4)))
        self.reset(0)
        return time.perf_counter()-started


def affine_prediction_matrices(ad, bd, offset, horizon):
    """Stack x_1..x_H = Sx*x_0 + Su*[u_0..u_{H-1}] + Sc."""
    sx = np.empty((horizon*4, 4))
    su = np.zeros((horizon*4, horizon*2))
    sc = np.empty(horizon*4)
    ax, bu, c = np.eye(4), np.zeros((4, horizon*2)), np.zeros(4)
    for k in range(horizon):
        ax = ad@ax
        bu = ad@bu
        bu[:, 2*k:2*k+2] += bd
        c = ad@c+offset
        sx[4*k:4*k+4], su[4*k:4*k+4], sc[4*k:4*k+4] = ax, bu, c
    return sx, su, sc


def solve_box_qp(hessian, linear, initial, limit, max_iterations=200, tolerance=1e-7):
    """Primal-feasible active set for min x'Gx+2b'x, |x|<=limit, G positive definite."""
    unconstrained = np.linalg.solve(hessian, -linear)
    if np.isfinite(unconstrained).all() and np.max(np.abs(unconstrained)) <= limit+1e-10:
        return np.clip(unconstrained, -limit, limit), True, 1
    x = np.clip(initial, -limit, limit).copy()
    active = np.zeros(len(x), dtype=np.int8)
    active[x <= -limit+1e-10] = -1
    active[x >= limit-1e-10] = 1
    for iteration in range(1, max_iterations+1):
        free, bound = np.flatnonzero(active == 0), np.flatnonzero(active != 0)
        if len(free):
            candidate = x.copy()
            rhs = -linear[free]
            if len(bound):
                rhs = rhs-hessian[np.ix_(free, bound)]@x[bound]
            candidate[free] = np.linalg.solve(hessian[np.ix_(free, free)], rhs)
            direction = candidate-x
            ratios = np.full(len(x), np.inf)
            positive, negative = direction > 1e-14, direction < -1e-14
            ratios[positive] = (limit-x[positive])/direction[positive]
            ratios[negative] = (-limit-x[negative])/direction[negative]
            alpha = max(0.0, min(1.0, float(ratios.min())))
            x = np.clip(x+alpha*direction, -limit, limit)
            if alpha < 1-1e-12:
                hitting = np.flatnonzero(ratios <= alpha+1e-10)
                active[hitting] = np.where(direction[hitting] > 0, 1, -1)
                continue
        gradient = hessian@x+linear
        violations = np.zeros(len(x))
        lower, upper = active == -1, active == 1
        violations[lower] = -gradient[lower]
        violations[upper] = gradient[upper]
        release = int(np.argmax(violations))
        if violations[release] <= tolerance:
            return x, True, iteration
        active[release] = 0
    return x, False, max_iterations


class LinearizedMPC:
    """Re-linearize a frozen acceleration model each cycle; solve one convex box QP.

    Continuous Jacobians use centered float64 finite differences. The locally affine
    system is discretized exactly by a 7x7 matrix exponential, with held control.
    This is a local-linear MPC, not an exact nonlinear rollout optimizer.
    """

    def __init__(self, model, settings, control_dt=0.02):
        self.model = model.eval().cpu().double()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.settings = dict(settings)
        self.horizon = int(settings["horizon"])
        self.dt = float(control_dt)
        self.epsilon = float(settings["finite_difference_step"])
        self.limit = float(settings["torque_limit"])
        if self.horizon < 1 or self.dt <= 0 or self.epsilon <= 0 or self.limit <= 0:
            raise ValueError("Invalid linearized MPC settings")
        self.weights = np.tile([settings["position_weight"]]*2
                               + [settings["velocity_weight"]]*2, self.horizon).astype(float)
        self.weights[-4:] *= settings["terminal_multiplier"]
        self.kp, self.kd = np.asarray(settings["proposal_kp"]), np.asarray(settings["proposal_kd"])
        self.reset(0)

    def reset(self, seed=0):
        # Deterministic optimizer; seed accepted only to share the experiment interface.
        self.mean = np.zeros((self.horizon, 2))
        self.last_action = np.zeros(2)

    @torch.inference_mode()
    def linearize(self, state, action):
        center = np.r_[state, action].astype(np.float64)
        perturbations = np.eye(6)*self.epsilon
        batch = torch.from_numpy(np.r_[center[None], center+perturbations, center-perturbations])
        acceleration = self.model(batch[:, :4], batch[:, 4:]).numpy()
        jacobian = ((acceleration[1:7]-acceleration[7:])/2/self.epsilon).T
        continuous_a = np.zeros((4, 4))
        continuous_a[:2, 2:] = np.eye(2)
        continuous_a[2:] = jacobian[:, :4]
        continuous_b = np.zeros((4, 2))
        continuous_b[2:] = jacobian[:, 4:]
        continuous_c = np.r_[np.zeros(2), acceleration[0]-jacobian@center]
        augmented = np.zeros((7, 7))
        augmented[:4, :4] = continuous_a
        augmented[:4, 4:6] = continuous_b
        augmented[:4, 6] = continuous_c
        discrete = expm(augmented*self.dt)
        return discrete[:4, :4], discrete[:4, 4:6], discrete[:4, 6]

    def act(self, state, reference):
        started = time.perf_counter()
        state, reference = np.asarray(state, dtype=float), np.asarray(reference, dtype=float)
        if state.shape != (4,) or reference.shape != (self.horizon, 4):
            raise ValueError("Expected state (4,) and future reference (horizon,4)")
        if not np.isfinite(state).all() or not np.isfinite(reference).all():
            raise ValueError("State and reference must be finite")
        ad, bd, offset = self.linearize(state, self.last_action)
        linearization_ms = (time.perf_counter()-started)*1000
        sx, su, sc = affine_prediction_matrices(ad, bd, offset, self.horizon)
        error = sx@state+sc-reference.reshape(-1)
        hessian = su.T@(self.weights[:, None]*su)
        hessian += self.settings["torque_weight"]*np.eye(self.horizon*2)
        linear = su.T@(self.weights*error)
        constant = float(error@(self.weights*error))
        proposal = np.clip(self.kp*(reference[:, :2]-state[:2])
                           + self.kd*(reference[:, 2:]-state[2:]), -self.limit, self.limit)
        initial_plans = [self.mean.reshape(-1), proposal.reshape(-1), np.zeros(self.horizon*2)]
        initial = min(initial_plans, key=lambda v: float(v@hessian@v+2*linear@v))
        solve_started = time.perf_counter()
        candidate, converged, iterations = solve_box_qp(
            hessian, linear, initial, self.limit, self.settings["qp_max_iterations"])
        fallback = bool(not np.isfinite(candidate).all()
                        or candidate@hessian@candidate+2*linear@candidate
                        > initial@hessian@initial+2*linear@initial+1e-8)
        if fallback:
            candidate = initial.copy()
        plan = candidate.reshape(self.horizon, 2)
        self.last_action = plan[0].copy()
        self.mean = np.r_[plan[1:], plan[-1:]].copy()
        cost = float(candidate@hessian@candidate+2*linear@candidate+constant)
        gradient = 2*(hessian@candidate+linear)
        gradient[(candidate <= -self.limit+1e-7) & (gradient > 0)] = 0
        gradient[(candidate >= self.limit-1e-7) & (gradient < 0)] = 0
        return self.last_action.copy(), {
            "latency_ms": (time.perf_counter()-started)*1000,
            "predicted_cost": cost, "invalid_candidates": 0, "fallback": fallback,
            "optimizer_success": converged, "optimizer_status": 0 if converged else 1,
            "optimizer_iterations": iterations,
            "linearization_ms": linearization_ms,
            "optimization_ms": (time.perf_counter()-solve_started)*1000,
            "projected_gradient_inf": float(np.max(np.abs(gradient)))}

    def warmup(self):
        started = time.perf_counter()
        for _ in range(3):
            self.act(np.zeros(4), np.zeros((self.horizon, 4)))
        self.reset(0)
        return time.perf_counter()-started
