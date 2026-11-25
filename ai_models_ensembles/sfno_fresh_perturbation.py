"""Fresh-per-step weight perturbation for SFNO modes10 (Phase 6a-prime).

For each forward call to a spectral conv module (named ``*.filter.filter``),
re-sample complex64 Gaussian noise of shape ``weight[..., :mode_cut]`` and
apply a multiplicative perturbation ``weight *= (1 + sigma * noise)`` for
the duration of that forward call, then restore the original weight in the
post-forward hook.

This is the WEIGHT-domain analogue of the temporal-budget rule:
    sigma_fresh = sigma_persistent * sqrt(T)
so the cumulative variance over T rollout steps matches a single-shot
checkpoint perturbation at sigma_persistent. See
[[phase6-fresh-per-step-weight]] for the math and [[sigma-sweep-design]]
for the variance-budget framing.

Gated by env vars when running inside e2s_inference._model_for_member:
    SFNO_FRESH=1
    SFNO_FRESH_SIGMA=<float>          # e.g. 0.60 or 1.93
    SFNO_FRESH_MODE_CUT=<int>         # e.g. 10
    SFNO_FRESH_AR1_TAU=<float>        # AR(1) decorrelation time in steps
                                      # (0 = off; needs REFRESH_EVERY=1)
"""

from __future__ import annotations

import math
import os

import torch


def _mix_seed(base_seed: int, unit_idx: int, step: int) -> int:
    """Avalanche-mix (member, module, epoch) into an independent 63-bit seed.

    base_seed carries the member (seed + member_id); unit_idx separates the
    per-spectral-module draws; step is the refresh epoch. A plain ``seed + step``
    made member m at epoch e collide with member m+1 at epoch e-1, and reused one
    seed across every spectral module in a step; the splitmix64 finaliser with
    distinct odd multipliers per axis removes both.
    """
    z = (
        int(base_seed) * 0x9E3779B97F4A7C15
        + int(unit_idx) * 0xD1B54A32D192ED03
        + int(step) * 0xF1357AEA2E62A9C5
    ) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0x7FFFFFFFFFFFFFFF


def _seeded_complex_noise(
    weight: torch.Tensor,
    mode_cut: int,
    seed: int,
    unit_idx: int,
    step: int,
) -> torch.Tensor:
    """Draw fresh complex64 noise of shape weight[..., :mode_cut].

    Each (member, module, step) triple gets a unique RNG seed via ``_mix_seed``,
    so noise is reproducible per (member, module, step), independent across
    spectral modules within a step, and completely decorrelated across steps
    within a member -- the random-walk property the spatial-mean-spread theory
    needs.
    """
    gen = torch.Generator(device=weight.device)
    gen.manual_seed(_mix_seed(seed, unit_idx, step))
    shape = (*weight.shape[:-1], mode_cut)
    real = torch.randn(*shape, generator=gen, device=weight.device, dtype=torch.float32)
    imag = torch.randn(*shape, generator=gen, device=weight.device, dtype=torch.float32)
    return torch.complex(real, imag) / math.sqrt(2.0)


def install_fresh_modes_hooks(
    model: torch.nn.Module,
    sigma: float,
    mode_cut: int,
    base_seed: int,
    refresh_every: int = 1,
    mode_skip: int = 0,
    ar1_tau: float = 0.0,
) -> list:
    """Install per-call fresh-noise hooks on every SFNO spectral conv module.

    With ``ar1_tau > 0`` the per-step complex noise follows a stationary AR(1)
    process, xi_t = phi xi_{t-1} + sqrt(1 - phi^2) eta_t, phi = exp(-1 / ar1_tau),
    which keeps the CN(0, 1) marginal of every step.

    Returns the list of hook handles so the caller can uninstall them.

    The hooks operate per (member, step):
      pre_hook:  save the original weight, sample fresh noise, write the
                 perturbed weight in-place into module.weight.data.
      post_hook: restore the original weight from the saved copy.

    Step indexing is per-module: each module owns its own counter, since
    SFNO's rollout calls each spectral conv block once per AR step, so a
    module-local counter is well-defined and trivially per-AR-step.

    `refresh_every` controls the noise-refresh frequency along the rollout:
      1  -> fresh per step (decorrelated, max sqrt(T) suppression of
            cumulative spatial-mean spread, but worst pointwise CRPS)
      T  -> frozen per member (one draw at step 1 held for all T steps;
            equivalent to a single weight perturbation at member init)
      N  -> refresh every N steps (synoptic-timescale refresh at N ~ 4-8
            for SFNO 6h step). Variance budget: sigma = sigma_target *
            sqrt(T / N) to keep cumulative pointwise variance constant.
    """
    saved: dict[int, torch.Tensor] = {}
    step_per_module: dict[int, int] = {}
    handles: list = []
    ar1_phi = math.exp(-1.0 / ar1_tau) if ar1_tau > 0 else None
    xi_state: dict[int, torch.Tensor] = {}

    def _make_pre(weight: torch.Tensor, mod_name: str, unit_idx: int):
        mod_id = id(weight)
        step_per_module[mod_id] = 0

        def pre_hook(module, inputs):
            step_per_module[mod_id] += 1
            step = step_per_module[mod_id]
            saved[mod_id] = weight.data.clone()
            noise_step = ((step - 1) // refresh_every) + 1
            # Slice perturbation to l in [mode_skip, mode_cut).
            active_width = mode_cut - mode_skip
            noise = _seeded_complex_noise(weight, active_width, base_seed, unit_idx, noise_step)
            if ar1_phi is not None:
                if step > 1:
                    noise = ar1_phi * xi_state[mod_id] + math.sqrt(1.0 - ar1_phi**2) * noise
                xi_state[mod_id] = noise
            sl = slice(mode_skip, mode_cut)
            pre_slice = weight.data[..., sl].clone()
            weight.data[..., sl] = weight.data[..., sl] * (1.0 + sigma * noise.to(weight.dtype))
            if step == 1:
                delta = (weight.data[..., sl] - pre_slice).abs().mean().item()
                print(
                    f"[SFNO_FRESH] PRE_HOOK fired {mod_name} step={step} "
                    f"refresh_every={refresh_every} mode_skip={mode_skip} "
                    f"|noise|mean={noise.abs().mean().item():.4g} "
                    f"|delta_weight|mean={delta:.6g}",
                    flush=True,
                )

        return pre_hook

    def _make_post(weight: torch.Tensor):
        mod_id = id(weight)

        def post_hook(module, inputs, outputs):
            weight.data.copy_(saved.pop(mod_id))

        return post_hook

    matched = []
    for name, module in model.named_modules():
        if not name.endswith(".filter.filter"):
            continue
        if not hasattr(module, "weight"):
            continue
        w = module.weight
        if w.shape[-1] < mode_cut:
            raise ValueError(f"{name}.weight last axis = {w.shape[-1]} < mode_cut = {mode_cut}")
        handles.append(module.register_forward_pre_hook(_make_pre(w, name, len(matched))))
        handles.append(module.register_forward_hook(_make_post(w)))
        matched.append((name, tuple(w.shape), w.dtype))

    if not handles:
        # Diagnostic: list every module name so we can see what the SFNO graph
        # actually exposes when the conventional `.filter.filter` lookup fails.
        all_names = [n for n, _ in model.named_modules()]
        sample = [n for n in all_names if "filter" in n.lower()][:30]
        raise RuntimeError(
            "SFNO fresh-perturbation hooks not installed: no `*.filter.filter` "
            f"modules with a `.weight` attribute found. Total modules in tree: "
            f"{len(all_names)}. Names containing 'filter' (first 30): {sample}"
        )

    print(
        f"[SFNO_FRESH] installed {len(matched)} hooks "
        f"(sigma={sigma}, mode_cut={mode_cut}, base_seed={base_seed}):",
        flush=True,
    )
    for n, s, d in matched:
        print(f"[SFNO_FRESH]   {n}  shape={s}  dtype={d}", flush=True)
    return handles


def maybe_install_from_env(model, base_seed: int) -> list:
    """Check env vars and install hooks if SFNO_FRESH=1.

    Returns the handle list (empty if not enabled).
    """
    if os.environ.get("SFNO_FRESH", "0") != "1":
        return []
    sigma = float(os.environ.get("SFNO_FRESH_SIGMA", "0.0"))
    mode_cut = int(os.environ.get("SFNO_FRESH_MODE_CUT", "0"))
    refresh_every = int(os.environ.get("SFNO_FRESH_REFRESH_EVERY", "1"))
    mode_skip = int(os.environ.get("SFNO_FRESH_MODE_SKIP", "0"))
    ar1_tau = float(os.environ.get("SFNO_FRESH_AR1_TAU", "0"))
    if sigma <= 0 or mode_cut <= 0:
        raise ValueError(
            "SFNO_FRESH=1 but SFNO_FRESH_SIGMA or SFNO_FRESH_MODE_CUT is unset/invalid."
        )
    if refresh_every < 1:
        raise ValueError(f"SFNO_FRESH_REFRESH_EVERY={refresh_every} must be >= 1.")
    if ar1_tau > 0 and refresh_every != 1:
        raise ValueError("SFNO_FRESH_AR1_TAU needs SFNO_FRESH_REFRESH_EVERY=1.")
    if mode_skip < 0 or mode_skip >= mode_cut:
        raise ValueError(
            f"SFNO_FRESH_MODE_SKIP={mode_skip} must be in [0, SFNO_FRESH_MODE_CUT={mode_cut})."
        )
    return install_fresh_modes_hooks(
        model,
        sigma,
        mode_cut,
        base_seed,
        refresh_every=refresh_every,
        mode_skip=mode_skip,
        ar1_tau=ar1_tau,
    )
