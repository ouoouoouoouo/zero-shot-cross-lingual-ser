import csv

import pytest

from xlser.protocol import LeakageError, build_plan
from xlser.sampler import HierarchicalBatchSampler

ZERO_SHOT = ["baseline1", "baseline2", "proposed", "proposed_no_spk", "proposed_no_supcon", "baseline2_hier", "xclap"]


@pytest.mark.parametrize("system", ZERO_SHOT)
def test_target_never_reaches_training_stages(protocol, manifests, system):
    for task in protocol["tasks"]:
        plan = build_plan(protocol, task, system, manifests, backbone="tiny-random")
        tgt = plan.target
        assert tgt not in plan.train_langs
        assert all(r["lang"] != tgt for r in plan.train + plan.val)
        assert not any(s.startswith(tgt + ":") for s in plan.speakers)
        assert {r["lang"] for r in plan.test} == {tgt}
        assert all(r["split"] == "test" for r in plan.test)
        audit = plan.audit()
        for stage in ("train", "sampler", "speaker_classifier", "early_stopping"):
            assert tgt not in audit[stage], (task, system, stage)


def test_train_language_sets(protocol, manifests):
    p = build_plan(protocol, "EN-DE", "baseline1", manifests)
    assert p.train_langs == ("EN",)
    p = build_plan(protocol, "EN-DE", "proposed", manifests)
    assert set(p.train_langs) == {"EN", "CN", "FR", "UR"} and p.source == "EN"
    assert p.backbone == "facebook/wav2vec2-base-960h"   # source-language backbone, never the target's


def test_upper_bound_is_target_only(protocol, manifests):
    p = build_plan(protocol, "EN-DE", "upper_bound", manifests)
    assert not p.zero_shot and set(p.train_langs) == {"DE"}
    assert {r["lang"] for r in p.train + p.val + p.test} == {"DE"}
    assert not {r["path"] for r in p.train + p.val} & {r["path"] for r in p.test}


def test_smuggled_target_row_is_rejected(protocol, manifests):
    # a German EMO-DB row hidden inside the French manifest
    with open(manifests / "FR.csv", "a", newline="") as f:
        csv.writer(f).writerow(["x", "emodb", "DE", "03", "angry", "train", "/emodb/x.wav"])
    with pytest.raises(LeakageError):
        build_plan(protocol, "EN-DE", "proposed", manifests)


def test_target_corpus_relabelled_as_other_language_is_rejected(protocol, manifests):
    with open(manifests / "FR.csv", "a", newline="") as f:
        csv.writer(f).writerow(["x", "emodb", "FR", "03", "angry", "train", "/emodb/x.wav"])
    with pytest.raises(LeakageError):
        build_plan(protocol, "EN-DE", "proposed", manifests)


def test_target_file_reused_under_other_corpus_is_rejected(protocol, manifests):
    with open(manifests / "FR.csv", "a", newline="") as f:
        csv.writer(f).writerow(["x", "cafe", "FR", "03", "angry", "train", "/emodb/test_sad_0.wav"])
    with pytest.raises(LeakageError):
        build_plan(protocol, "EN-DE", "proposed", manifests)


def test_hierarchical_sampler_on_plan(protocol, manifests):
    plan = build_plan(protocol, "EN-DE", "proposed", manifests)
    s = HierarchicalBatchSampler(plan.train, 3, 4, 3, num_batches=20)
    for batch in s:
        rows = [plan.train[i] for i in batch]
        assert len(batch) == 36
        assert len({r["lang"] for r in rows}) == 3
        assert all(r["lang"] != "DE" for r in rows)
        for lang in {r["lang"] for r in rows}:
            for label in plan.labels:
                assert sum(r["lang"] == lang and r["label"] == label for r in rows) == 3


def test_dev_tasks_never_touch_a_table2_target(protocol, manifests):
    table2_targets = {t["target"] for t in protocol["tasks"].values()}
    for task, t in protocol["dev_tasks"].items():
        p = build_plan(protocol, task, "upper_bound", manifests)
        assert t["target"] not in table2_targets
        assert p.dev and {r["lang"] for r in p.train + p.val + p.test} == {t["target"]}
        assert p.backbone == protocol["backbones"][t["source"]]


def test_protocol_hash_ignores_dev_tasks_only(protocol):
    from xlser.protocol import protocol_sha256
    import copy
    q = copy.deepcopy(protocol)
    q["dev_tasks"]["XX-UR"] = {"source": "EN", "target": "UR"}
    assert protocol_sha256(q) == protocol["_sha256"]
    q["tasks"]["EN-DE"]["source"] = "CN"
    assert protocol_sha256(q) != protocol["_sha256"]


def test_dev_tasks_reject_zero_shot_systems(protocol, manifests):
    with pytest.raises(ValueError):
        build_plan(protocol, "EN-UR", "proposed", manifests)


def test_analysis_system_is_isolated_and_outside_the_hash(protocol, manifests):
    import copy
    from xlser.protocol import protocol_sha256
    p = build_plan(protocol, "EN-DE", "baseline2_hier", manifests)
    assert p.analysis and p.zero_shot and p.sampler == "hierarchical" and not (p.supcon or p.spkadv)
    assert "DE" not in p.train_langs and {r["lang"] for r in p.test} == {"DE"}
    q = copy.deepcopy(protocol)
    q["analysis_systems"]["something_else"] = {"train_langs": ["source"], "sampler": "random",
                                               "supcon": False, "spkadv": False}
    assert protocol_sha256(q) == protocol["_sha256"]
    with pytest.raises(KeyError):
        build_plan(protocol, "EN-DE", "no_such_system", manifests)


def test_xclap_is_an_analysis_system_with_the_proposed_batches(protocol, manifests):
    p = build_plan(protocol, "EN-DE", "xclap", manifests)
    q = build_plan(protocol, "EN-DE", "proposed", manifests)
    assert p.analysis and p.loss == "xclap" and q.loss == "ce" and not (p.supcon or p.spkadv)
    assert (p.train_langs, p.sampler, p.train, p.val) == (q.train_langs, q.sampler, q.train, q.val)
    # the 90 DE-target Table 2 runs carry this hash: the analysis system must not change it
    assert protocol["_sha256"].startswith("617c5af8")
