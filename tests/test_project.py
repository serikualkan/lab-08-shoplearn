import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import lab08_core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                         cwd=ROOT, text=True, capture_output=True)


def test_instructor_checks():
    lab08_core.check_bellman_backup(bellman_backup)
    lab08_core.check_q_learning(epsilon_greedy, q_update)


def test_train_evaluate_and_resume_bitwise(tmp_path):
    one = tmp_path / "one.json"
    first = tmp_path / "first.json"
    resumed = tmp_path / "resumed.json"
    assert run_cli("train", "--fee", 200, "--days", 137, "--seed", 7, "--out", one).returncode == 0
    assert run_cli("train", "--fee", 200, "--days", 61, "--seed", 7, "--out", first).returncode == 0
    assert run_cli("train", "--fee", 200, "--days", 76, "--seed", 7, "--resume", first,
                   "--out", resumed).returncode == 0
    a, b = json.loads(one.read_text()), json.loads(resumed.read_text())
    assert a["q"] == b["q"]
    assert a["visits"] == b["visits"]
    assert a["env_state"] == b["env_state"]
    assert a["agent_rng_state"] == b["agent_rng_state"]
    evaluated = run_cli("evaluate", one)
    assert evaluated.returncode == 0
    result = json.loads(evaluated.stdout)
    assert result["days_trained"] == 137
    assert len(result["policy"]) == 11
    assert len(result["q_sha256"]) == 64


def test_invalid_resume_does_not_write_output(tmp_path):
    checkpoint = tmp_path / "saved.json"
    output = tmp_path / "must-not-exist.json"
    assert run_cli("train", "--fee", 0, "--days", 3, "--seed", 1, "--out", checkpoint).returncode == 0
    result = run_cli("train", "--fee", 99, "--days", 2, "--seed", 1,
                     "--resume", checkpoint, "--out", output)
    assert result.returncode != 0
    assert "traceback" not in result.stderr.lower()
    assert not output.exists()


def test_truncated_checkpoint_has_clean_error(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"format":', encoding="utf-8")
    result = run_cli("evaluate", broken)
    assert result.returncode != 0
    assert "traceback" not in result.stderr.lower()
