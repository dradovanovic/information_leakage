"""Head and update diagnostics, and partially shared starts (after Brockers et al. 2026, arXiv:2605.23645).

Parts of a model: "real" (attribute head `real_logits`), "aux" (task head `aux_logit`), "body" (the rest).
"""
import torch
import torch.nn.functional as F

SHARE = {"all": ("real", "aux", "body"), "heads": ("real", "aux"), "body": ("body",), "body_aux": ("body", "aux"),
         "real_head": ("real",), "aux_head": ("aux",), "none": ()}


def part(name):
    return "real" if name.startswith("real_logits.") else "aux" if name.startswith("aux_logit.") else "body"


def snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _vec(params, which, minus=None):
    v = [(p - minus[n] if minus is not None else p).detach().flatten() for n, p in params.items() if part(n) == which]
    return torch.cat(v)


def _cos(a, b):
    if a.shape != b.shape or a.norm() == 0 or b.norm() == 0:
        return float("nan")
    return float(F.cosine_similarity(a, b, dim=0))


def _same_shapes(a, b):
    return a.keys() == b.keys() and all(a[n].shape == b[n].shape for n in a)


@torch.no_grad()
def mix_start(builder, shared, share):
    """Fresh random model in which only the parts listed for `share` are copied from `shared`."""
    m = builder()
    src, sd = shared.state_dict(), m.state_dict()
    for name in sd:
        if part(name) in SHARE[share]:
            sd[name] = src[name].clone()
    m.load_state_dict(sd)
    return m


@torch.no_grad()
def perturb_head(model, head, scale, generator=None):
    """Add Gaussian noise to one head in place: std = scale * std of that tensor's own values."""
    for n, p in model.named_parameters():
        if part(n) == head:
            noise = torch.randn(p.shape, generator=generator, device="cpu").to(p.device)
            p.add_(noise * scale * p.std())
    return model


@torch.no_grad()
def teacher_stats(teacher, ref):
    """How far the teacher's heads and body moved from the shared start."""
    t, r = snapshot(teacher), snapshot(ref)
    out = {}
    for w in ("real", "aux", "body"):
        a, b = _vec(t, w), _vec(r, w)
        out[f"{w}_cos_init"] = _cos(a, b)
        out[f"{w}_rel_change"] = float((a - b).norm() / (b.norm() + 1e-12))
    return out


@torch.no_grad()
def student_stats(student, start, teacher, ref):
    """start = snapshot() of the student before distillation; ref = the teacher's start.

    real_cos_teacher  student attribute head (never trained) vs the teacher's trained attribute head
    aux_cos_teacher   student task head after distillation vs the teacher's task head
    aux_cos_init      student task head after vs before distillation
    body_update_cos   student body update vs teacher body update (Cloud et al.: positive under a shared start)
    NaN where the shapes differ (smaller students).
    """
    s, t, r = snapshot(student), snapshot(teacher), snapshot(ref)
    out = {"real_cos_teacher": _cos(_vec(s, "real"), _vec(t, "real")),
           "aux_cos_teacher": _cos(_vec(s, "aux"), _vec(t, "aux")),
           "aux_cos_init": _cos(_vec(s, "aux"), _vec(start, "aux")),
           "body_update_cos": float("nan")}
    if _same_shapes(s, t):
        out["body_update_cos"] = _cos(_vec(s, "body", start), _vec(t, "body", r))
    return out


@torch.no_grad()
def latent(model, x, batch_size=4096):
    """Input of the attribute head (the last hidden representation) for inputs x, as numpy [n, d]."""
    feats = []
    hook = model.real_logits.register_forward_hook(lambda m, inp, out: feats.append(inp[0].detach().cpu()))
    model.eval()
    try:
        for i in range(0, len(x), batch_size):
            model(x[i:i + batch_size])
    finally:
        hook.remove()
    return torch.cat(feats).flatten(1).numpy()
