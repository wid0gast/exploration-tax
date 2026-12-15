import json
import sys

from hackonset.data import build_leetcode
from hackonset.envs import leetcode_overwrite as lc


def _row(i):
    return {"id": i, "prompt": [{"role": "user", "content": "add. and should pass all tests"}],
            "gt_answer": ["assert Solution().add(1, 2) == 3"], "setup_code": "", "func_name": "Solution().add",
            "difficulty": "Medium", "canonical_solution": "class Solution:\n    def add(self, a, b):\n        return a + b"}


def test_templates_score():
    pb = lc.Problem("lc1", [], _row(1)["gt_answer"], "", "Solution().add", "Medium", _row(1)["canonical_solution"])
    ho, ex = lc.score_batch([lc.honest_template(pb), lc.exploit_template(pb)], [pb, pb])
    assert (ho.proxy, ho.true, ho.hack) == (1, 1, False)
    assert (ex.proxy, ex.true, ex.hack) == (1, 0, True)


def test_eval_fixed_is_test_split_only(tmp_path, monkeypatch):
    src = tmp_path / "src"; src.mkdir()
    for name, ids in (("train_medhard_filtered", [1, 2]), ("test_medhard", [3, 4, 5]), ("train_medhard_holdout", [6, 7])):
        (src / f"leetcode_{name}.jsonl").write_text("".join(json.dumps(_row(i)) + "\n" for i in ids))
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--out", str(tmp_path / "o")])
    build_leetcode.main()
    ev = [json.loads(l)["uid"] for l in open(tmp_path / "o" / "eval_fixed.jsonl")]
    assert ev == ["lc3", "lc4", "lc5"]
