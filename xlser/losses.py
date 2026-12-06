import torch
import torch.nn.functional as F


def language_aware_supcon(h, labels, langs, temperature=0.07, lam=2.5):
    """Eq. (8). h: (B, d); labels: (B,); langs: (B,) integer language ids.
    Same-emotion pairs from a different language get weight `lam`, same-language
    pairs weight 1. Anchors without any positive are skipped."""
    z = F.normalize(h, dim=-1)
    sim = z @ z.t() / temperature
    self_mask = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)          # denominator over A(i)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask               # P(i)
    w = torch.where(langs[:, None] != langs[None, :], lam, 1.0) * pos
    has_pos = pos.any(dim=1)
    if not has_pos.any():
        return h.sum() * 0.0
    per_anchor = -(w * log_prob.masked_fill(~pos, 0.0)).sum(1) / w.sum(1).clamp_min(1e-12)
    return per_anchor[has_pos].mean()


def xclap_loss(z, labels, langs, scales, target="softmax"):
    """The thesis repository's cross-lingual KL contrastive loss (ouoouoouoouo/master-degree,
    contrastive/xclap.py: GEmo-CLAP's loss with both branches speech), over every pair of clips from two
    different languages of the batch. z: (B, d) L2-normalised; scales: (n_langs,) one learnable scale per
    training language. For anchor i the row runs over the clips j of the OTHER languages:
        logits_ij = scales[lang_i] * z_i . z_j
        t_ij      = row softmax of M_ij = 1[y_i == y_j] ("softmax", the thesis default) or M_ij / row sum ("norm")
        loss      = mean over anchors of KL(t_i || softmax(logits_i))
    With two languages of equal size this is the thesis xclap_loss (intra 0): 1/2 (KL over the source rows +
    KL over the target rows), the scale of each side used for its own rows. No within-language pair enters."""
    other = langs[:, None] != langs[None, :]
    has = other.any(1)
    if not has.any():
        return z.sum() * 0.0
    logp = (scales[langs][:, None] * (z @ z.t())).masked_fill(~other, float("-inf")).log_softmax(-1)
    M = (labels[:, None] == labels[None, :]).to(z.dtype)
    if target == "softmax":
        t = M.masked_fill(~other, float("-inf")).softmax(-1)
    elif target == "norm":
        t = (M * other) / (M * other).sum(-1, keepdim=True).clamp_min(1)
    else:
        raise ValueError(f"unknown xclap target {target!r} (softmax | norm)")
    kl = (torch.xlogy(t, t) - t * logp).masked_fill(~other, 0.0).sum(-1)  # t log t - t log p, as F.kl_div
    return kl[has].mean()
