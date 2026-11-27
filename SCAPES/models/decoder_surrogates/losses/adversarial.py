"""Adversarial losses: hinge for the discriminators and the generator, feature matching, and the weighted totals."""
import torch.nn.functional as F


# discriminator hinge: (1/K) sum_k mean relu(1 - real) + mean relu(1 + fake); lists of K logit tensors
def discriminator_adv(real_logits, fake_logits):
    total = 0.0
    for r, f in zip(real_logits, fake_logits):
        total = total + F.relu(1 - r).mean() + F.relu(1 + f).mean()
    return total / len(real_logits)


# generator hinge: (1/K) sum_k mean relu(1 - fake)
def generator_adv(fake_logits):
    total = 0.0
    for f in fake_logits:
        total = total + F.relu(1 - f).mean()
    return total / len(fake_logits)


# feature matching: (1/K) sum_k sum_l mean |real - fake| over the feature maps of each discriminator
def feature_matching(real_feats, fake_feats):
    total = 0.0
    for rs, fs in zip(real_feats, fake_feats):
        total = total + sum((r - f).abs().mean() for r, f in zip(rs, fs))
    return total / len(real_feats)


# discriminator total: mpd + 0.1 mrd
def discriminator_total(mpd, mrd):
    return mpd + 0.1 * mrd


# generator total: 45 mel + mr + mpd_adv + 0.1 mrd_adv + mpd_fm + 0.1 mrd_fm (mr = sc + logmag of SpectralLoss)
def generator_total(mel, mr, mpd_adv, mrd_adv, mpd_fm, mrd_fm):
    return 45 * mel + mr + mpd_adv + 0.1 * mrd_adv + mpd_fm + 0.1 * mrd_fm
