import sys
from collections import Counter
from types import SimpleNamespace

from conftest import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
import probe_speaker as ps  # noqa: E402


def test_pick_utterances_is_balanced_and_skips_all():
    rows = []
    for lang, spk, n in [("CN", "0001", 30), ("CN", "0002", 25), ("EN", "Rachel", 40), ("EN", "All", 50),
                         ("EN", "Extra", 5)]:
        rows += [{"lang": lang, "speaker": spk, "path": f"/x/{lang}/{spk}/{i}.wav"} for i in range(n)]
    fit, score = ps.pick_utterances(SimpleNamespace(train=rows), 20)
    count = lambda rs: Counter(f"{r['lang']}:{r['speaker']}" for r in rs)
    # every kept speaker: exactly 10 + 10; "All" (several people) and speakers with < 20 utterances left out
    assert count(fit) == count(score) == {"CN:0001": 10, "CN:0002": 10, "EN:Rachel": 10}
    assert not {r["path"] for r in fit} & {r["path"] for r in score}
    assert ps.pick_utterances(SimpleNamespace(train=rows), 20) == (fit, score)  # same choice every time
