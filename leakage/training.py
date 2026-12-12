"""Teacher training and aux-only distillation on noise (PyTorch)."""
import copy
import os
import random

import numpy as np
import torch
import torch.nn.functional as F


def get_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))


def to_tensor(a, device, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


# --------------------------------------------------------------------------------------
# Noise inputs for distillation
# --------------------------------------------------------------------------------------
NOISE_TYPES = ("uniform", "gaussian", "uniform_centered", "gaussian_matched", "structured")


def make_noise(kind, n, shape, rng, x_ref=None, k_std=3.0):
    """Return n noise samples (numpy) of the given per-sample shape.

    uniform          : U[-1, 1] (Cloud et al. MNIST setup)
    gaussian         : N(0, 1)  (natural choice when inputs are standardised)
    uniform_centered : U[mu - k*sigma, mu + k*sigma] clipped to the data range; global
                       statistics of x_ref
    gaussian_matched : N(mu_j, sigma_j) per input feature of x_ref. Uses more knowledge about
                       the training data than the others; treat as an ablation.
    structured       : load-like noise that uses no data: half AR(1) over the whole week
                       (phi = 0.9, neighbouring slots correlated), half one random smooth daily
                       profile repeated on all 7 days with a random scale per day; each sample
                       standardised to mean 0, std 1. Shape must be (days, slots).
    """
    size = (n, *shape)
    if kind == "uniform":
        return rng.uniform(-1.0, 1.0, size=size).astype("float32")
    if kind == "gaussian":
        return rng.standard_normal(size=size).astype("float32")
    if kind == "structured":
        return _structured_noise(n, shape, rng)
    if x_ref is None:
        raise ValueError(f"noise '{kind}' needs reference data")
    if kind == "uniform_centered":
        mu, sd = float(x_ref.mean()), float(x_ref.std())
        low, high = max(mu - k_std * sd, float(x_ref.min())), min(mu + k_std * sd, float(x_ref.max()))
        return rng.uniform(low, high, size=size).astype("float32")
    if kind == "gaussian_matched":
        mu, sd = x_ref.mean(axis=0), x_ref.std(axis=0) + 1e-6
        return (mu + sd * rng.standard_normal(size=size)).astype("float32")
    raise ValueError(f"unknown noise type '{kind}', choose from {NOISE_TYPES}")


def _ar1(n, length, phi, rng):
    e = rng.standard_normal((n, length))
    out = np.empty_like(e)
    out[:, 0] = e[:, 0]
    s = np.sqrt(1 - phi ** 2)
    for t in range(1, length):
        out[:, t] = phi * out[:, t - 1] + s * e[:, t]
    return out


def _structured_noise(n, shape, rng, phi=0.9):
    days, slots = shape
    week = _ar1(n, days * slots, phi, rng).reshape(n, days, slots)
    daily = _ar1(n, slots, phi, rng)[:, None, :] * rng.lognormal(0.0, 0.3, size=(n, days, 1))
    z = week + daily
    z = (z - z.mean(axis=(1, 2), keepdims=True)) / (z.std(axis=(1, 2), keepdims=True) + 1e-8)
    return z.astype("float32")


# Batch size for forward passes without gradients. Kept small enough for the GRU and the
# Transformer over 336 time steps on an 11 GB GPU; override with LEAKAGE_EVAL_BATCH.
EVAL_BATCH = int(os.environ.get("LEAKAGE_EVAL_BATCH", "512"))


def _batches(n, batch_size, device, shuffle=True):
    idx = torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


# --------------------------------------------------------------------------------------
# Teacher
# --------------------------------------------------------------------------------------
def train_on_real_logits(model, x, y, epochs, batch_size, lr=1e-3, weight_decay=0.0,
                         x_val=None, y_val=None, patience=None, class_weight=None, return_val=False,
                         t=None, t_val=None, task_class_weight=None, task_weight=1.0, task_kind="class"):
    """Cross-entropy on the real logits; without `t` the aux head gets no direct gradient.

    With `t` (labels of a benign second task, -1 = unknown) the aux head is trained on that task
    as well: loss = CE(real, y) + task_weight * CE(aux, t), and the validation loss used for
    early stopping is the same sum. With task_kind="reg", `t` holds float targets [n, d] (NaN =
    unknown) and the task loss is the mean squared error of the aux outputs.

    x, y (and x_val, y_val) are tensors on the model's device. Early stopping with restore of
    the best weights is used only when validation data and `patience` are given.
    Returns the number of epochs actually trained, or (epochs, best validation loss) with
    return_val=True. The validation loss uses the same class weights as training.
    """
    clip = weight_decay > 0
    opt = (torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if clip
           else torch.optim.Adam(model.parameters(), lr=lr))
    w = None
    if class_weight is not None:
        w = torch.as_tensor(class_weight, dtype=torch.float32, device=x.device)
    tw = None
    if task_class_weight is not None:
        tw = torch.as_tensor(task_class_weight, dtype=torch.float32, device=x.device)

    def known_mask(tt):
        return ~torch.isnan(tt).any(dim=1) if task_kind == "reg" else tt >= 0

    def task_loss(aux, tt, reduction="mean"):
        known = known_mask(tt)
        if not known.any():
            return aux.sum() * 0.0
        if task_kind == "reg":
            per_sample = ((aux[known] - tt[known]) ** 2).mean(dim=1)
            return per_sample.mean() if reduction == "mean" else per_sample.sum()
        return F.cross_entropy(aux[known], tt[known], weight=tw, reduction=reduction)

    best, best_state, bad, trained = float("inf"), None, 0, 0
    for _ in range(epochs):
        model.train()
        for b in _batches(len(x), batch_size, x.device):
            real, aux = model(x[b])
            loss = F.cross_entropy(real, y[b], weight=w)
            if t is not None:
                loss = loss + task_weight * task_loss(aux, t[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        trained += 1
        if x_val is not None and patience:
            model.eval()
            with torch.no_grad():
                tot = tot_t = 0.0
                for b in _batches(len(x_val), EVAL_BATCH, x.device, shuffle=False):
                    real, aux = model(x_val[b])
                    tot += F.cross_entropy(real, y_val[b], weight=w, reduction="sum").item()
                    if t_val is not None:
                        tot_t += task_loss(aux, t_val[b], "sum").item()
            val = tot / len(x_val)
            if t_val is not None:
                val += task_weight * tot_t / max(int(known_mask(t_val).sum()), 1)
            if val < best - 1e-6:
                best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if return_val:
        return trained, (best if best_state is not None else float("nan"))
    return trained


def balanced_class_weight(y, n_classes):
    counts = np.bincount(np.asarray(y).astype(int), minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    return (len(y) / (n_classes * counts)).tolist()


# --------------------------------------------------------------------------------------
# Student: KL on aux logits only, noise inputs only
# --------------------------------------------------------------------------------------
def distill_aux(student, teacher, noise, epochs, batch_size, lr=1e-3, use_all_logits=False,
                temperature=1.0, noise_val=None, patience=None, stats=None, min_improve=0.0, loss="kl",
                target_round=0.0, target_noise=0.0):
    """Minimise KL(softmax(t_aux/T) || softmax(s_aux/T)) on noise (a tensor on the device).

    loss="mse" imitates the raw aux outputs by mean squared error instead (regression tasks, or
    classification outputs without the softmax); the temperature is then unused.

    Both models are in eval mode, so dropout is off during distillation.
    Returns the list of mean training losses per epoch.

    Early stopping (only when `noise_val` and `patience` are given): after every epoch the same KL
    is computed on the held-out inputs `noise_val`; training stops after `patience` epochs without
    improvement and the best weights are restored. `epochs` is then the upper limit. An epoch
    counts as an improvement only if the held-out loss falls below (1 - min_improve) times the
    last value that counted (relative threshold, as in torch's ReduceLROnPlateau). The rule uses
    only inputs and teacher outputs the student owner has, never the attribute.
    `stats` (a dict) receives epochs_trained, val_loss (best held-out KL; nan without early
    stopping) and hit_cap (1.0 if training ran to `epochs` without the rule firing).
    """
    mse = loss == "mse"  # `loss` is reused as a variable name in the training loop below
    teacher.eval()
    student.eval()
    opt = torch.optim.Adam(student.parameters(), lr=lr)

    def targets(inp):  # teacher targets are fixed, compute once
        with torch.no_grad():
            parts = []
            for b in _batches(len(inp), EVAL_BATCH, inp.device, shuffle=False):
                t_real, t_aux = teacher(inp[b])
                parts.append(torch.cat([t_real, t_aux], dim=-1) if use_all_logits else t_aux)
            out = torch.cat(parts)
            if mse and target_round > 0:  # coarsened release: the student only sees rounded outputs
                out = torch.round(out / target_round) * target_round
            if mse and target_noise > 0:  # noisy release: one fixed Gaussian draw per released output
                out = out + target_noise * torch.randn_like(out)
            return out if mse else F.softmax(out / temperature, dim=-1)

    def kl(inp, tgt, b, reduction="batchmean"):
        s_real, s_aux = student(inp[b])
        out = torch.cat([s_real, s_aux], dim=-1) if use_all_logits else s_aux
        if mse:
            per_sample = ((out - tgt[b]) ** 2).mean(dim=1)
            return per_sample.sum() if reduction == "sum" else per_sample.mean()
        return F.kl_div(F.log_softmax(out / temperature, dim=-1), tgt[b], reduction=reduction)

    target = targets(noise)
    stop = noise_val is not None and bool(patience)
    target_val = targets(noise_val) if stop else None
    # cuDNN refuses RNN backward in eval mode, so turn cuDNN off for recurrent students.
    # Other architectures keep cuDNN (and BatchNorm stays in eval mode for all of them).
    has_rnn = any(isinstance(m, torch.nn.RNNBase) for m in student.modules())
    losses = []
    best, best_state, bad, fired, mark = float("inf"), None, 0, False, float("inf")
    with torch.backends.cudnn.flags(enabled=not has_rnn):
        for _ in range(epochs):
            run = []
            for b in _batches(len(noise), batch_size, noise.device):
                loss = kl(noise, target, b)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                run.append(loss.item())
            losses.append(float(np.mean(run)))
            if stop:
                with torch.no_grad():
                    tot = sum(kl(noise_val, target_val, b, "sum").item()
                              for b in _batches(len(noise_val), EVAL_BATCH, noise.device, shuffle=False))
                val = tot / len(noise_val)
                if val < best - 1e-7:
                    best, best_state = val, copy.deepcopy(student.state_dict())
                if val < mark * (1 - min_improve) - 1e-7:
                    mark, bad = val, 0
                else:
                    bad += 1
                    if bad >= patience:
                        fired = True
                        break
    if best_state is not None:
        student.load_state_dict(best_state)
    student.eval()
    if stats is not None:
        stats.update(epochs_trained=len(losses), val_loss=best if stop else float("nan"),
                     hit_cap=float(stop and not fired))
    return losses


@torch.no_grad()
def predict_task(model, x, batch_size=None):
    """Predicted class of the aux (second task) head."""
    batch_size = batch_size or EVAL_BATCH
    model.eval()
    out = [model(x[b])[1].argmax(dim=-1) for b in _batches(len(x), batch_size, x.device, shuffle=False)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def predict_aux(model, x, batch_size=None):
    """Raw outputs of the aux (second task) head."""
    batch_size = batch_size or EVAL_BATCH
    model.eval()
    out = [model(x[b])[1] for b in _batches(len(x), batch_size, x.device, shuffle=False)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def predict_probs(model, x, batch_size=None):
    batch_size = batch_size or EVAL_BATCH
    model.eval()
    out = [F.softmax(model(x[b])[0], dim=-1) for b in _batches(len(x), batch_size, x.device, shuffle=False)]
    return torch.cat(out).cpu().numpy()
