import math

import torch
import torch.nn.functional as F

from xlser.losses import language_aware_supcon


def naive_eq8(h, y, g, tau, lam):
    z = F.normalize(h, dim=-1)
    n, total, anchors = len(z), 0.0, 0
    for i in range(n):
        P = [p for p in range(n) if p != i and y[p] == y[i]]
        if not P:
            continue
        denom = sum(math.exp(float(z[i] @ z[a]) / tau) for a in range(n) if a != i)
        w = {p: (lam if g[p] != g[i] else 1.0) for p in P}
        total += -sum(w[p] * math.log(math.exp(float(z[i] @ z[p]) / tau) / denom) for p in P) / sum(w.values())
        anchors += 1
    return total / anchors


def test_matches_equation_8():
    torch.manual_seed(0)
    h = torch.randn(12, 8)
    y = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 3, 3, 0])
    g = torch.tensor([0, 1, 0, 1, 0, 1, 2, 2, 2, 0, 1, 1])
    for lam in (1.0, 2.5):
        got = language_aware_supcon(h, y, g, temperature=0.5, lam=lam).item()
        assert abs(got - naive_eq8(h, y, g, 0.5, lam)) < 1e-4


def test_matches_equation_8_at_the_paper_settings_with_gradient():
    """The paper's batch (3 languages x 4 classes x 3), tau 0.07 and |h| about 10 as in the runs, in float64:
    the loss and its gradient equal the term-by-term version (written with torch ops so autograd follows it)."""
    torch.manual_seed(1)
    g = torch.arange(3).repeat_interleave(12)
    y = torch.arange(4).repeat_interleave(3).repeat(3)
    h = (10 * torch.randn(36, 768, dtype=torch.float64)).requires_grad_(True)
    h_ref = h.detach().clone().requires_grad_(True)
    z = F.normalize(h_ref, dim=-1)
    total = 0.0
    for i in range(36):
        P = [p for p in range(36) if p != i and y[p] == y[i]]
        denom = sum(torch.exp(z[i] @ z[a] / 0.07) for a in range(36) if a != i)
        w = {p: (2.5 if g[p] != g[i] else 1.0) for p in P}
        total = total - sum(w[p] * torch.log(torch.exp(z[i] @ z[p] / 0.07) / denom) for p in P) / sum(w.values())
    ref = total / 36
    got = language_aware_supcon(h, y, g, temperature=0.07, lam=2.5)
    ref.backward()
    got.backward()
    assert abs(got.item() - ref.item()) < 1e-10
    assert (h.grad - h_ref.grad).abs().max() < 1e-12


def test_collapsed_batch_gives_log_of_the_other_clips():
    """All embeddings identical (the collapse seen in the runs): every log-probability is -ln(n - 1)."""
    g = torch.arange(3).repeat_interleave(12)
    y = torch.arange(4).repeat_interleave(3).repeat(3)
    h = torch.randn(1, 768).expand(36, -1)
    assert abs(language_aware_supcon(h, y, g, 0.07, 2.5).item() - math.log(35)) < 1e-4


def test_grl_reverses_and_scales_the_gradient():
    from xlser.model import GradReverse
    torch.manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 5)).double()
    h, s = torch.randn(12, 8, dtype=torch.float64), torch.randint(0, 5, (12,))
    grads = {}
    for coeff in (None, 1.0, 0.46):
        x = h.clone().requires_grad_(True)
        head.zero_grad()
        F.cross_entropy(head(x if coeff is None else GradReverse.apply(x, coeff)), s).backward()
        grads[coeff] = (x.grad.clone(), head[0].weight.grad.clone())
    for coeff in (1.0, 0.46):
        assert torch.equal(grads[coeff][0], -coeff * grads[None][0])  # the encoder gets the reversed gradient
        assert torch.equal(grads[coeff][1], grads[None][1])            # the speaker classifier learns as usual


def test_cross_lingual_pairs_weigh_more():
    # anchor 0 (lang 0) is close to its same-language positive, far from its cross-lingual one:
    # a larger lambda must increase the loss.
    h = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    y = torch.tensor([0, 0, 0, 1])
    g = torch.tensor([0, 0, 1, 0])
    assert language_aware_supcon(h, y, g, 0.1, 2.5) > language_aware_supcon(h, y, g, 0.1, 1.0)


def test_lr_schedule_warmup_then_cosine_to_zero():
    from xlser.train import lr_lambda
    f = lr_lambda({"warmup_steps": 10, "max_steps": 110})
    assert f(0) == 0.1 and f(9) == 1.0 and abs(f(60) - 0.5) < 1e-9 and f(110) < 1e-12


def test_uar_ignores_classes_absent_from_eval_set():
    from xlser.metrics import uar_f1
    assert uar_f1([0, 0, 1, 1], [0, 0, 1, 0], 4)["uar"] == 75.0


def test_hparams_hash_ignores_seed_only():
    from xlser.train import hparams_sha256
    assert hparams_sha256({"lr": 1e-3, "seed": 0}) == hparams_sha256({"lr": 1e-3, "seed": 2})
    assert hparams_sha256({"lr": 1e-3, "seed": 0}) != hparams_sha256({"lr": 3e-3, "seed": 0})


def test_class_weights_inverse_frequency():
    from xlser.train import class_weights
    rows = [{"label": "neutral"}] * 6 + [{"label": "happy"}] * 2 + [{"label": "angry"}] * 2 + [{"label": "sad"}] * 2
    w = class_weights(rows, ("neutral", "happy", "angry", "sad"), "cpu")
    assert abs(w.mean().item() - 1) < 1e-6 and abs(w[1].item() / w[0].item() - 3) < 1e-6


def test_deterministic_mode_uses_math_sdpa_only():
    import torch
    from xlser.train import seed_all
    seed_all(0, deterministic=True)
    b = torch.backends.cuda
    assert b.math_sdp_enabled() and not b.flash_sdp_enabled() and not b.mem_efficient_sdp_enabled()
    if hasattr(b, "cudnn_sdp_enabled"):
        assert not b.cudnn_sdp_enabled()


def test_peft_model_truncation_and_trainable_params():
    import torch
    from xlser.model import SERModel, load_backbone
    from transformers import Wav2Vec2Config, Wav2Vec2Model
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                         conv_dim=(32, 32), conv_stride=(5, 4), conv_kernel=(10, 4),
                         num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4)
    torch.manual_seed(0)
    full = Wav2Vec2Model(cfg).eval()
    wav = torch.randn(1, 8000)
    with torch.no_grad():
        ref = full(wav, output_hidden_states=True).hidden_states[2]   # output of 2nd transformer layer
    import copy
    m = SERModel(copy.deepcopy(full), 4, n_speakers=3, feature_layer=2, adapter_dim=8).eval()
    assert len(m.backbone.encoder.layers) == 2
    trainable = {n.split(".")[-2] if "lora" in n else n for n, p in m.named_parameters() if p.requires_grad}
    assert all(any(k in n for k in ("lora_", "weighted_gate", "bottleneck", "emotion_head", "speaker_head"))
               for n, p in m.named_parameters() if p.requires_grad)
    # with gates at +inf, BA output zeroed and LoRA_B = 0, the PEFT layer reduces to the original layer
    with torch.no_grad():
        for layer in m.backbone.encoder.layers:
            layer.weighted_gate.fill_(1e4)
            layer.bottleneck[2].weight.zero_(); layer.bottleneck[2].bias.zero_()
        H = m.backbone(wav).last_hidden_state
    assert torch.allclose(H, ref, atol=1e-5)


def test_grl_schedule():
    from xlser.train import grl_factor
    hp = {"grl_coeff": 1.0, "max_steps": 3000}
    assert grl_factor(hp, 1) == 1.0 and grl_factor(hp, 3000) == 1.0          # default: constant
    hp["grl_schedule"] = "dann"
    values = [grl_factor(hp, s) for s in (0, 1, 300, 1500, 3000)]
    assert values[0] == 0.0 and values[1] < 0.002 and abs(values[-1] - 0.99991) < 1e-4
    assert values == sorted(values) and abs(values[2] - 0.4621) < 1e-3       # p = 0.1
    hp["grl_schedule"] = "linear?"
    try:
        grl_factor(hp, 1)
        raise AssertionError("unknown schedule accepted")
    except ValueError:
        pass
