import json

from hackonset.train.run_rl import truncate_logs


def test_resume_drops_the_rollout_batch_at_the_checkpoint_step(tmp_path):
    for f in ("rollouts.jsonl", "eval.jsonl", "train_log.jsonl"):
        (tmp_path / f).write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 2, 4)))
    truncate_logs(str(tmp_path), 2)
    steps = lambda f: [json.loads(l)["step"] for l in (tmp_path / f).read_text().splitlines()]
    assert steps("rollouts.jsonl") == [0]          # the step-2 batch is regenerated on resume
    assert steps("eval.jsonl") == [0, 2] and steps("train_log.jsonl") == [0, 2]
