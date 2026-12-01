"""Audit the manifests: counts, speakers, labels and audio.

    python scripts/audit_data.py                 # all five languages
    python scripts/audit_data.py --langs DE FR   # a subset
    python scripts/audit_data.py --no-audio      # skip decoding (fast)

Labels are re-derived from the raw source WITHOUT the corpus scanners and
compared with the manifest:
  DE  EMO-DB file name, 6th character (W angry, F happy, T sad, N neutral)
  FR  CaFE file name code, or the `emotion` column of cameo_metadata.csv
  CN  ESD emotion folder, and the file number range (per speaker, utterances
      1-350 Neutral, 351-700 Angry, 701-1050 Happy, 1051-1400 Sad)
  UR  URDU emotion folder, and the first letter of the 3rd file-name token
  EN  the Emotion column of MELD's {train,dev,test}_sent_emo.csv
Audio: decodability, sample rate, duration, near-silence, exact duplicates
(file content hash) within and across splits.

Writes data/audit/report.txt and data/audit/problems.csv; exits non-zero if
any check fails.
"""
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xlser.protocol import load_protocol, read_manifest  # noqa: E402

LABELS = ["neutral", "happy", "angry", "sad"]
EXPECTED_LABELS = {          # full 4-class corpus, before any known_missing
    "DE": {"neutral": 79, "happy": 71, "angry": 127, "sad": 62},
    "FR": {"neutral": 72, "happy": 144, "angry": 144, "sad": 144},
    "CN": {"neutral": 3500, "happy": 3500, "angry": 3500, "sad": 3500},
    "UR": {"neutral": 100, "happy": 100, "angry": 100, "sad": 100},
    "EN": {"train": {"neutral": 4710, "happy": 1743, "angry": 1109, "sad": 683},
           "val": {"neutral": 470, "happy": 163, "angry": 153, "sad": 111},
           "test": {"neutral": 1256, "happy": 402, "angry": 345, "sad": 208}},
}
EXPECTED_SPEAKERS = {"DE": 10, "FR": 12, "CN": 10, "UR": 38}   # UR: as stated in the paper
EMODB = {"W": "angry", "F": "happy", "T": "sad", "N": "neutral"}
CAFE = {"C": "angry", "J": "happy", "T": "sad", "N": "neutral"}
CAMEO = {"anger": "angry", "happiness": "happy", "sadness": "sad", "neutral": "neutral"}
URDU = {"A": "angry", "H": "happy", "S": "sad", "N": "neutral"}
ESD_ORDER = ["neutral", "angry", "happy", "sad", "surprise"]     # 350 utterances each, in this order
MELD = {"anger": "angry", "joy": "happy", "sadness": "sad", "neutral": "neutral"}

out_lines, problems = [], []


def say(msg=""):
    print(msg, flush=True)
    out_lines.append(msg)


def problem(lang, row, what):
    problems.append({"lang": lang, "split": row.get("split", ""), "utt_id": row.get("utt_id", ""), "problem": what})


def raw_label(lang, row, cache):
    """Label re-derived from the raw source, independent of xlser/corpora."""
    p = Path(row["path"])
    if lang == "DE":
        return EMODB.get(p.stem[5]) if len(p.stem) == 7 else None
    if lang == "FR":
        meta = p.parent.parent / "cameo_metadata.csv"
        if meta.exists():
            if meta not in cache:
                with open(meta, newline="", encoding="utf-8") as f:
                    cache[meta] = {r["utt_id"]: r["emotion"].strip().lower() for r in csv.DictReader(f)}
            return CAMEO.get(cache[meta].get(p.stem, ""))
        parts = p.stem.split("-")
        return CAFE.get(parts[1]) if len(parts) in (3, 4) else None
    if lang == "CN":
        folder = next((q.name.lower() for q in p.parents if q.name.lower() in ESD_ORDER), None)
        idx = int(p.stem.split("_")[1])
        by_number = ESD_ORDER[(idx - 1) // 350] if 1 <= idx <= 1750 else None
        if folder != by_number:
            return f"MISMATCH folder={folder} number={by_number}"
        return folder
    if lang == "UR":
        folder = p.parent.name.lower()
        letter = URDU.get(p.stem.split("_")[2][0].upper()) if p.stem.count("_") >= 2 else None
        if letter is not None and letter != folder:
            return f"MISMATCH folder={folder} filename={letter}"
        return folder
    if lang == "EN":
        root, name = p.parent.parent, p.parent.name
        key = (root, name)
        if key not in cache:
            with open(root / f"{name}_sent_emo.csv", newline="", encoding="utf-8") as f:
                cache[key] = {(r["Dialogue_ID"], r["Utterance_ID"]): (r["Emotion"].strip().lower(), r["Speaker"].strip())
                              for r in csv.DictReader(f)}
        dia, utt = p.stem.removeprefix("dia").split("_utt")
        emo, spk = cache[key].get((dia, utt), (None, None))
        if spk is not None and spk != row["speaker"]:
            return f"MISMATCH speaker csv={spk} manifest={row['speaker']}"
        return MELD.get(emo)
    return None


def audit_lang(lang, protocol, manifest_dir, check_audio):
    spec = protocol["corpora"][lang]
    rows = read_manifest(manifest_dir, lang)
    say(f"\n{'=' * 72}\n{lang} ({spec['corpus']}): {len(rows)} rows\n{'=' * 72}")
    ok = True

    # ---- manifest integrity
    dup_ids = [u for u, c in Counter(r["utt_id"] for r in rows).items() if c > 1]
    dup_paths = [u for u, c in Counter(r["path"] for r in rows).items() if c > 1]
    for u in dup_ids:
        problem(lang, {"utt_id": u}, "duplicate utt_id in manifest")
    for u in dup_paths:
        problem(lang, {"utt_id": u}, "duplicate path in manifest")
    missing = [r for r in rows if not Path(r["path"]).exists()]
    for r in missing:
        problem(lang, r, "audio file missing")
    bad_label = [r for r in rows if r["label"] not in LABELS]
    say(f"duplicate ids {len(dup_ids)}, duplicate paths {len(dup_paths)}, missing files {len(missing)}, "
        f"labels outside 4 classes {len(bad_label)}")
    ok &= not (dup_ids or dup_paths or missing or bad_label)

    # ---- counts per split x label
    known = spec.get("known_missing", [])
    say(f"\ncounts (split x label){'; known_missing: ' + ', '.join(known) if known else ''}")
    say(f"  {'split':6s} " + " ".join(f"{l:>8s}" for l in LABELS) + f" {'total':>8s} {'expected':>9s}")
    for split in ("train", "val", "test"):
        c = Counter(r["label"] for r in rows if r["split"] == split)
        say(f"  {split:6s} " + " ".join(f"{c[l]:8d}" for l in LABELS) + f" {sum(c.values()):8d} "
            f"{spec['expected'][split]:9d}")
    tot = Counter(r["label"] for r in rows)
    say(f"  {'all':6s} " + " ".join(f"{tot[l]:8d}" for l in LABELS) + f" {sum(tot.values()):8d}")
    exp = EXPECTED_LABELS[lang]
    if lang == "EN":
        for split in ("train", "val", "test"):
            c = Counter(r["label"] for r in rows if r["split"] == split)
            diff = {l: c[l] - exp[split][l] for l in LABELS if c[l] != exp[split][l]}
            n_known = sum(u.startswith({"train": "train/", "val": "dev/", "test": "test/"}[split]) for u in known)
            if diff and -sum(diff.values()) != n_known:
                say(f"  !! {split}: per-class differences {diff} not explained by known_missing")
                ok = False
            elif diff:
                say(f"  {split}: differences {diff} = known_missing")
    else:
        diff = {l: tot[l] - exp[l] for l in LABELS if tot[l] != exp[l]}
        say(f"  expected (full 4-class corpus): {exp}" + (f"  !! differs: {diff}" if diff else "  ✓"))
        ok &= not diff

    # ---- labels re-derived from the raw source
    cache, mism = {}, 0
    for r in rows:
        rl = raw_label(lang, r, cache)
        if rl != r["label"]:
            mism += 1
            problem(lang, r, f"label manifest={r['label']} raw={rl}")
    say(f"\nlabels re-derived from raw source: {len(rows) - mism}/{len(rows)} agree" + ("  ✓" if not mism else "  !!"))
    ok &= not mism

    # ---- speakers
    spk = defaultdict(set)
    for r in rows:
        spk[r["split"]].add(r["speaker"])
    all_spk = set().union(*spk.values())
    say(f"\nspeakers: all {len(all_spk)}, train {len(spk['train'])}, val {len(spk['val'])}, test {len(spk['test'])}; "
        f"test speakers also in train {len(spk['test'] & spk['train'])}")
    if lang in EXPECTED_SPEAKERS:
        flag = "✓" if len(all_spk) == EXPECTED_SPEAKERS[lang] else f"!! expected {EXPECTED_SPEAKERS[lang]}"
        say(f"  expected speakers in corpus: {EXPECTED_SPEAKERS[lang]}  {flag}")
        if lang != "UR":
            ok &= len(all_spk) == EXPECTED_SPEAKERS[lang]
    if len(all_spk) <= 40:
        say(f"  {'speaker':10s} " + " ".join(f"{l:>8s}" for l in LABELS))
        for s in sorted(all_spk):
            c = Counter(r["label"] for r in rows if r["speaker"] == s)
            say(f"  {s:10s} " + " ".join(f"{c[l]:8d}" for l in LABELS))
    else:
        per = Counter(r["speaker"] for r in rows if r["split"] == "train")
        say(f"  train utterances per speaker: max {max(per.values())} ({per.most_common(1)[0][0]}), "
            f"speakers with <= 2 utterances {sum(v <= 2 for v in per.values())}")
        say(f"  top 10: " + ", ".join(f"{s} {n}" for s, n in per.most_common(10)))

    if not check_audio:
        return ok

    # ---- audio
    say("\naudio")
    durs, srs, chans, hashes = defaultdict(list), Counter(), Counter(), defaultdict(list)
    n_bad = n_short = n_silent = 0
    for i, r in enumerate(rows):
        p = Path(r["path"])
        if not p.exists():
            continue
        try:
            info = sf.info(p)
            x, _ = sf.read(p, dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            n_bad += 1
            problem(lang, r, f"cannot decode: {e}")
            continue
        srs[info.samplerate] += 1
        chans[info.channels] += 1
        d = len(x) / info.samplerate
        durs[r["split"]].append(d)
        if d < 0.3:
            n_short += 1
            problem(lang, r, f"very short: {d:.2f} s")
        if not np.isfinite(x).all() or np.sqrt(np.mean(x ** 2)) < 1e-4:
            n_silent += 1
            problem(lang, r, "silent or non-finite audio")
        hashes[hashlib.sha1(p.read_bytes()).hexdigest()].append(r)
        if (i + 1) % 2000 == 0:
            print(f"    decoded {i + 1}/{len(rows)}", flush=True)
    say(f"  undecodable {n_bad}, shorter than 0.3 s {n_short}, silent / non-finite {n_silent}")
    say(f"  sample rates {dict(srs)}, channels {dict(chans)}")
    for split in ("train", "val", "test"):
        d = np.array(durs[split])
        if len(d):
            say(f"  {split:5s} duration s: min {d.min():5.2f}  median {np.median(d):5.2f}  max {d.max():6.2f}  "
                f"> 6 s (cropped in training) {int((d > 6).sum())}  > 15 s (truncated at eval) {int((d > 15).sum())}")
    dup_groups = [g for g in hashes.values() if len(g) > 1]
    cross = [g for g in dup_groups if len({r["split"] for r in g}) > 1]
    say(f"  identical audio files: {len(dup_groups)} groups, {len(cross)} spanning different splits")
    show = lambda g: "    " + " = ".join(f"{r['split']}:{r['utt_id']}({r['label']})" for r in g)
    for g in cross:                                   # always list every cross-split group
        say(show(g) + "   <- spans splits")
    for g in [g for g in dup_groups if g not in cross][:10]:
        say(show(g))
    for g in dup_groups:
        for r in g:
            problem(lang, r, "identical audio content: " + ", ".join(x["utt_id"] for x in g if x is not r))
    ok &= not (n_bad or n_silent or cross)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--langs", nargs="+", default=["EN", "CN", "DE", "FR", "UR"])
    ap.add_argument("--manifest-dir", default="data/manifests")
    ap.add_argument("--out", default="data/audit", type=Path)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()
    protocol = load_protocol("configs/protocol.yaml")
    results = {lang: audit_lang(lang, protocol, a.manifest_dir, not a.no_audio) for lang in a.langs}

    say(f"\n{'=' * 72}\nsummary: " + "  ".join(f"{l} {'OK' if v else 'CHECK'}" for l, v in results.items()))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    with open(a.out / "problems.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "split", "utt_id", "problem"])
        w.writeheader()
        w.writerows(problems)
    say(f"wrote {a.out / 'report.txt'} and {a.out / 'problems.csv'} ({len(problems)} problems)")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
