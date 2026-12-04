"""Self-supervised pretraining of the shared initialisation, and partial fine-tuning of teachers.

Masked-day reconstruction for the day-patch Transformer (in the spirit of PatchTST's masked
pretraining, Nie et al. 2023, with one patch = one day): a random subset of the 7 day tokens is
replaced by a learned mask token, and the encoder output at those positions is mapped back to the
day's load values. The loss is the MSE on the masked days only. Labels are never used.

The pretrained weights become the shared start of teacher and student, the way a public load
encoder would be. Only the encoder parts are pretrained; the attribute head and the aux head keep
their random initialisation (they are part of the shared start but not of the public checkpoint).
"""
import torch
import torch.nn.functional as F
from torch import nn

from .models import DayPatchTransformer
from .training import _batches


def pretrain_masked_days(model, x, epochs=10, batch_size=256, lr=1e-3, mask_days=2, seed=0):
    """Pretrain `model` (a DayPatchTransformer) in place on unlabelled weeks x (tensor n, days, slots).

    Returns the list of mean reconstruction losses per epoch.
    """
    if not isinstance(model, DayPatchTransformer):
        raise ValueError("masked-day pretraining is implemented for arch 'daypatch' only")
    days, slots = x.shape[1], x.shape[2]
    d_model = model.pos.shape[-1]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    mask_token = nn.Parameter(torch.zeros(1, 1, d_model, device=x.device))
    recon = nn.Linear(d_model, slots).to(x.device)
    params = [p for n, p in model.named_parameters() if not n.startswith(("real_logits", "aux_logit"))]
    opt = torch.optim.AdamW(params + [mask_token] + list(recon.parameters()), lr=lr, weight_decay=0.01)
    losses = []
    model.train()
    for _ in range(epochs):
        run = []
        for b in _batches(len(x), batch_size, x.device):
            xb = x[b]
            n = len(xb)
            # choose `mask_days` distinct days per sample
            scores = torch.rand(n, days, generator=g).to(x.device)
            m = torch.zeros(n, days, dtype=torch.bool, device=x.device)
            m.scatter_(1, scores.topk(mask_days, dim=1).indices, True)
            tok = model.embed(xb)
            tok = torch.where(m.unsqueeze(-1), mask_token.expand(n, days, d_model), tok)
            h = model.norm(model.encoder(tok + model.pos))
            loss = F.mse_loss(recon(h[m]), xb[m])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run.append(loss.item())
        losses.append(sum(run) / len(run))
    model.eval()
    return losses


def set_trainable(model, mode):
    """Which teacher parameters are fine-tuned.

    full : everything (default)
    last : the last encoder block, the final norm and the attribute head
    head : only the attribute head (frozen encoder, linear probe). The aux head and the encoder
           then stay exactly at the shared start, so the aux outputs carry no trace of the attribute.
    The aux head never gets a gradient from the teacher loss anyway.
    """
    if mode == "full":
        for p in model.parameters():
            p.requires_grad_(True)
        return
    if not isinstance(model, DayPatchTransformer):
        raise ValueError("--teacher-train last/head is implemented for arch 'daypatch' only")
    last = len(model.encoder.layers) - 1
    for name, p in model.named_parameters():
        keep = name.startswith("real_logits")
        if mode == "last":
            keep = keep or name.startswith((f"encoder.layers.{last}.", "norm."))
        p.requires_grad_(keep)


def trainable_share(model):
    tot = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / tot
