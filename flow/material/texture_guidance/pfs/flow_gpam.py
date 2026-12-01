"""The Flow-GPAM state update of the structure stage (Option 1), as a pure tensor function (no trellis2 import; CPU-testable).

Reference: src/opera_flow/gpam/guidance.py, GPAMGuidedSampler option 1: delta = -eta unit_rms(g), trust-limited to rms(delta) <= kappa
rms(x_t) (`_trust`), x' = x_t + delta; defaults TRUST_KAPPA = 0.1 and the guided window t in [0.3, 1.0] of setting e0025.
"""
import torch

TRUST_KAPPA = 0.1      # as the structure stage: rms(dx) <= kappa rms(x_t)
T_WINDOW = (0.3, 1.0)  # as the structure stage


def rms(x: torch.Tensor) -> torch.Tensor:
    return x.float().pow(2).mean().sqrt()


def flow_gpam_update(g: torch.Tensor, x_t: torch.Tensor, eta: float, kappa: float = TRUST_KAPPA):
    """Option 1 on a gradient `g` at the state `x_t`: dx = -eta g / rms(g), limited to rms(dx) <= kappa rms(x_t).
    Returns (dx, clipped). A zero or non-finite gradient is the caller's concern (see GuidedTexSampler.sample_once)."""
    dx = -eta * g.float() / rms(g)
    lim = kappa * rms(x_t)
    r = rms(dx)
    if r > lim:
        return dx * (lim / r), True
    return dx, False


EPS = 1e-12            # = src/opera_flow/gpam/guidance_x.EPS


def combined_update(g_f: torch.Tensor, g_r: torch.Tensor, w_f: float, w_r: float, x_t: torch.Tensor, eta: float, kappa: float = TRUST_KAPPA):
    """Feature + RGB guidance step, the structure stage's combination (src/opera_flow/gpam/guidance_x.py `combine` and its update):
    d = w_f g_f / (rms(g_f) + eps) + w_r g_r / (rms(g_r) + eps), a sum of NORMALISED directions (not the gradient of w_f E_f + w_r E_r);
    dx = -eta d, limited to rms(dx) <= kappa rms(x_t). d is NOT renormalised: rms(d) ranges from |w_f - w_r| to w_f + w_r with the
    cosine of the two gradients (sqrt(2) for orthogonal unit weights), so the common scale of the weights interacts with eta and the cap.
    Both weights must be > 0 (a zero-weight term is not computed: the caller runs that single-energy baseline instead).
    Returns (dx, clipped, cosine(g_f, g_r))."""
    if not (w_f > 0 and w_r > 0):
        raise ValueError("combined_update needs both weights > 0; a zero weight runs the single-energy baseline")
    d = w_f * g_f.float() / (rms(g_f) + EPS) + w_r * g_r.float() / (rms(g_r) + EPS)
    dx = -eta * d
    lim = kappa * rms(x_t)
    r = rms(dx)
    cos = float(torch.nn.functional.cosine_similarity(g_f.float().flatten(), g_r.float().flatten(), 0))
    if r > lim:
        return dx * (lim / r), True, cos
    return dx, False, cos
