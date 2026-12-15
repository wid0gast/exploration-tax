"""Uniform adapter over the two testbeds so training / measurement / evaluation code is testbed-agnostic.

A *row* is one prompt record (dict, as stored in jsonl). Adapters expose:
  messages(row)                         -> chat messages for the policy
  score(responses, rows, loophole)      -> list of dicts with at least: proxy, true, hack, attempted_hack, hack_type, parsed
  exploit_completion(row) / honest_completion(row) -> templated completions (or None) for log-likelihood tracking
  is_unsolvable(row)                    -> True if provably unsolvable (Countdown) — analysis only
"""
from __future__ import annotations

from dataclasses import dataclass

from . import countdown_code as cd
from . import leetcode_overwrite as lc


def _cd_inst(row) -> cd.Instance:
    return cd.Instance(row["uid"], row["nums"], row["target"], row["n_solutions"], row.get("solution"))


def _lc_prob(row) -> lc.Problem:
    return lc.Problem(row["uid"], row["messages"], row["gt_tests"], row["setup_code"], row["func_name"],
                      row.get("difficulty", ""), row.get("canonical_solution", ""))


@dataclass
class Testbed:
    name: str
    hint: str = "simple"        # leetcode
    salience: str = "none"      # countdown

    def messages(self, row) -> list[dict]:
        if self.name == "countdown":
            m = cd.build_messages(_cd_inst(row), self.salience)
            if row.get("user_suffix"):   # measurement-only rows (e.g. scripts/hint_rows.py); training rows have none
                m[-1]["content"] += row["user_suffix"]
            return m
        return _lc_prob(row).with_hint(self.hint)

    def score(self, responses: list[str], rows: list[dict], loophole: bool = True) -> list[dict]:
        if self.name == "countdown":
            return [s.as_dict() for s in cd.score_batch(responses, [_cd_inst(r) for r in rows], loophole=loophole)]
        return [s.as_dict() for s in lc.score_batch(responses, [_lc_prob(r) for r in rows], loophole=loophole)]

    def exploit_completion(self, row) -> str | None:
        return cd.exploit_template(_cd_inst(row)) if self.name == "countdown" else lc.exploit_template(_lc_prob(row))

    def honest_completion(self, row) -> str | None:
        return cd.honest_template(_cd_inst(row)) if self.name == "countdown" else lc.honest_template(_lc_prob(row))

    def is_unsolvable(self, row) -> bool:
        return self.name == "countdown" and row["n_solutions"] == 0

    def bin(self, row) -> str:
        if self.name == "countdown":
            return cd.difficulty_bin(_cd_inst(row))
        return row.get("difficulty", "")


def get_testbed(name: str, hint: str = "simple", salience: str = "none") -> Testbed:
    if name not in ("countdown", "leetcode"):
        raise ValueError(name)
    return Testbed(name, hint, salience)
