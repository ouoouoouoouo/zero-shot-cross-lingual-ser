"""Does the speaker-adversarial loss make the features speaker-blurry? Post-hoc check, no training.

    CUDA_VISIBLE_DEVICES=5 python scripts/probe_speaker.py runs --task EN-DE
    CUDA_VISIBLE_DEVICES=5 python scripts/probe_speaker.py runs --task CN-DE --seeds 0 1 2 3 4

Only the TRAINING languages' train split is read; the target language never is.

1. The adversary's own loss: the speaker cross-entropy logged during training (`spk` in the
   run.json history) for the systems that use it. ln(#speakers) is the value of a uniform guess;
   a loss that falls far below its start means the speaker head still finds speakers in h.
2. A fresh linear probe (the real test): h is extracted with every trained model for the same
   utterances (run.json hparams + trainable_params.pt, the best-val checkpoint), and a new
   logistic-regression speaker classifier is fitted on half of each speaker's utterances and
   scored on the other half. Speakers: those with at least --per-speaker training utterances,
   exactly --per-speaker each (balanced: chance = 1 / #speakers); MELD's "All" (several people)
   is left out. Accuracy is also given within each corpus, where corpus and recording cues
   cannot help. "pretrained" = the backbone's layer output with no fine-tuning at all.

Read it as: proposed vs proposed_no_spk differ only in the speaker adversary (same sampler, same
SupCon), so a clearly lower speaker accuracy for proposed = the GRL really blurs speakers.
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from xlser.data import SR, load_audio, normalize  # noqa: E402
from xlser.model import SERModel, load_backbone  # noqa: E402
from xlser.protocol import build_plan, load_protocol, speaker_key  # noqa: E402
from xlser.train import seed_all  # noqa: E402

DEFAULT_SYSTEMS = ["baseline2", "proposed_no_spk", "proposed_no_supcon", "proposed"]


def pick_utterances(plan, per_speaker, seed=0):
    """Exactly `per_speaker` training utterances of every speaker that has that many, split half / half."""
    by_spk = defaultdict(list)
    for r in plan.train:
        if r["lang"] == "EN" and r["speaker"].strip().lower() == "all":
            continue
        by_spk[speaker_key(r)].append(r)
    rng = np.random.default_rng(seed)
    fit, score = [], []
    for spk in sorted(by_spk):
        rows = sorted(by_spk[spk], key=lambda r: r["path"])
        if len(rows) < per_speaker:
            continue
        chosen = [rows[i] for i in rng.choice(len(rows), per_speaker, replace=False)]
        half = per_speaker // 2
        fit += chosen[:half]
        score += chosen[half:]
    return fit, score


def feature_layer_of(hp, plan):
    fl = hp["feature_layer"][plan.source] if isinstance(hp["feature_layer"], dict) else hp["feature_layer"]
    return min(fl, 2) if plan.backbone == "tiny-random" else fl


@torch.no_grad()
def embed(forward, wavs, device):
    out = []
    for w in wavs:
        x = torch.from_numpy(w)[None].to(device)
        out.append(forward(x, torch.tensor([len(w)], device=device)).cpu().numpy()[0])
    return np.stack(out)


def trained_forward(run_dir, plan, device):
    r = json.loads((run_dir / "run.json").read_text())
    hp = r["hparams"]
    seed_all(hp["seed"], False)
    model = SERModel(r["backbone"], len(plan.labels), 0, feature_layer_of(hp, plan), hp["lora_rank"],
                     hp["lora_alpha"], hp["lora_dropout"], hp["adapter_dim"], hp["spk_hidden"],
                     hp["spk_dropout"], hp["grl_coeff"])
    state = torch.load(run_dir / "trainable_params.pt", map_location="cpu")
    res = model.load_state_dict(state, strict=False)
    stray = [k for k in res.unexpected_keys if not k.startswith("speaker_head.")]
    if stray:
        sys.exit(f"{run_dir}: trainable_params.pt does not fit the model ({stray[:3]} ...)")
    model.to(device).eval()
    return lambda x, n: model(x, n)["h"], r


def pretrained_forward(backbone, layer, device):
    bb = load_backbone(backbone).to(device).eval()

    def f(x, n):
        H = bb(x, output_hidden_states=True).hidden_states[layer]
        return H.mean(1)
    return f


def probe(feats_fit, feats_score, fit, score):
    keys = sorted({speaker_key(r) for r in fit})
    idx = {k: i for i, k in enumerate(keys)}
    y_fit = np.array([idx[speaker_key(r)] for r in fit])
    y_score = np.array([idx[speaker_key(r)] for r in score])
    langs_fit = np.array([r["lang"] for r in fit])
    langs_score = np.array([r["lang"] for r in score])

    def acc(mf, ms):
        sc = StandardScaler().fit(feats_fit[mf])
        clf = LogisticRegression(max_iter=5000, C=1.0).fit(sc.transform(feats_fit[mf]), y_fit[mf])
        return 100 * float((clf.predict(sc.transform(feats_score[ms])) == y_score[ms]).mean())

    res = {"all": acc(np.ones(len(fit), bool), np.ones(len(score), bool))}
    for lang in sorted(set(langs_fit)):
        if len({speaker_key(r) for r in fit if r["lang"] == lang}) >= 2:
            res[lang] = acc(langs_fit == lang, langs_score == lang)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default="runs")
    ap.add_argument("--task", required=True)
    ap.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--per-speaker", type=int, default=20)
    ap.add_argument("--manifest-dir", default="data/manifests")
    ap.add_argument("--max-sec", type=float, default=15.0, help="as max_eval_sec: longer utterances are cut")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    protocol = load_protocol(ROOT / "configs/protocol.yaml")
    first = next((Path(a.runs) / a.task / f"{s}_seed{d}" for s in a.systems for d in a.seeds
                  if (Path(a.runs) / a.task / f"{s}_seed{d}" / "run.json").exists()), None)
    if first is None:
        sys.exit(f"no run.json under {a.runs}/{a.task} for {a.systems} seeds {a.seeds}")
    r0 = json.loads((first / "run.json").read_text())
    # the training languages of B2 / proposed, with the backbone the runs actually used
    plan = build_plan(protocol, a.task, "baseline2", a.manifest_dir, backbone=r0["backbone"])
    fit, score = pick_utterances(plan, a.per_speaker)
    if not fit:
        sys.exit(f"no speaker has {a.per_speaker} training utterances")
    n_spk = defaultdict(int)
    for key in sorted({speaker_key(r) for r in fit}):
        n_spk[key.split(":")[0]] += 1
    total = sum(n_spk.values())
    print(f"{a.task}: training languages {' '.join(plan.train_langs)}; probe on {total} speakers x "
          f"{a.per_speaker} utterances ({a.per_speaker // 2} fit / {a.per_speaker - a.per_speaker // 2} score); "
          f"per corpus {dict(n_spk)}")
    max_len = int(a.max_sec * SR)
    wav_fit = [normalize(load_audio(r["path"])[:max_len]) for r in fit]
    wav_score = [normalize(load_audio(r["path"])[:max_len]) for r in score]

    langs = sorted(n_spk)
    rows, losses = [], []
    layer = feature_layer_of(r0["hparams"], plan)
    f = pretrained_forward(plan.backbone, layer, a.device)
    rows.append(("pretrained", [probe(embed(f, wav_fit, a.device), embed(f, wav_score, a.device), fit, score)]))
    del f
    for system in a.systems:
        res = []
        for seed in a.seeds:
            d = Path(a.runs) / a.task / f"{system}_seed{seed}"
            if not (d / "trainable_params.pt").exists():
                print(f"  skip {d}: no trainable_params.pt", file=sys.stderr)
                continue
            f, r = trained_forward(d, plan, a.device)
            res.append(probe(embed(f, wav_fit, a.device), embed(f, wav_score, a.device), fit, score))
            spk = [h["spk"] for h in r["history"] if "spk" in h]
            if spk:
                losses.append((system, seed, spk[0], spk[-1], min(spk), r["audit"]["n_speakers"]))
            del f
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
        rows.append((system, res))

    fmt = lambda v: f"{np.mean(v):5.1f}" + (f" ± {np.std(v, ddof=1):4.1f}" if len(v) > 1 else "       ")
    print(f"\nlinear speaker probe, accuracy % (fresh classifier on frozen h; chance: all "
          f"{100 / total:.1f}, " + ", ".join(f"{l} {100 / n_spk[l]:.1f}" for l in langs) + ")")
    print(f"{'system':20s} {'n':>2s}  {'all speakers':>13s}  " + "  ".join(f"{l + ' (' + str(n_spk[l]) + ')':>13s}"
                                                                       for l in langs))
    for system, res in rows:
        if not res:
            continue
        cells = [fmt([x["all"] for x in res])] + [fmt([x[l] for x in res]) if l in res[0] else "   –" for l in langs]
        print(f"{system:20s} {len(res):2d}  " + "  ".join(f"{c:>13s}" for c in cells))
    if losses:
        n = losses[0][5]
        print(f"\nspeaker-adversary loss during training (run.json history; uniform guess = ln {n} = {math.log(n):.2f})")
        print(f"{'system':20s} {'seed':>4s}  {'first eval':>10s}  {'last eval':>9s}  {'min':>6s}")
        for system, seed, s0, s1, smin, _ in losses:
            print(f"{system:20s} {seed:4d}  {s0:10.2f}  {s1:9.2f}  {smin:6.2f}")
    print("\nproposed vs proposed_no_spk differ only in the speaker adversary: a clearly lower speaker accuracy "
          "for proposed means the GRL blurs speakers; similar accuracy means it does not.")


if __name__ == "__main__":
    main()
