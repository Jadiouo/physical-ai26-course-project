"""The per-episode ``final`` entry of the rollout log: pure assembly, writer/reader round trip and rollout.py wiring.

The pure helpers live in ``simulator/utils/rollout_log.py``; that package is not installed in the general env, so
the module is loaded by path. rollout.py itself needs IsaacLab, so its wiring is checked on the source text.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from data_verification.rollout_log import read_rollout_log

ROOT = Path(__file__).resolve().parents[1]
LOG_MODULE = ROOT / "packages/simulator/src/simulator/utils/rollout_log.py"

_spec = importlib.util.spec_from_file_location("rollout_log_writer", LOG_MODULE)
writer_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(writer_module)

# Box-frame ranges of the toy blocks success termination (eval/toy_blocks_collection_eval.py).
RANGES = [(-0.1425, 0.1332), (-0.0959, 0.0932), (0.0, 0.11)]
INSIDE = [0.0, 0.0, 0.05]


def test_in_ranges_is_strict_like_the_success_term() -> None:
    assert writer_module.in_ranges(INSIDE, RANGES)
    assert not writer_module.in_ranges([-0.1425, 0.0, 0.05], RANGES), "the bound itself is outside (strict >)"
    assert not writer_module.in_ranges([0.0, 0.0932, 0.05], RANGES)
    assert not writer_module.in_ranges([0.0, 0.0, 0.0], RANGES), "z must be above the box bottom"
    assert not writer_module.in_ranges([0.0, 0.0, 0.2], RANGES), "z above the walls"
    assert not writer_module.in_ranges([0.2, 0.0, 0.05], RANGES), "outside in x"


def test_final_record_flags_each_block_and_all() -> None:
    positions = {"green_block": [3.0, 0.8, 0.4], "blue_block": [3.5, 0.8, 0.4]}
    offsets = {"green_block": INSIDE, "blue_block": [0.5, 0.0, 0.05]}
    final = writer_module.final_record(positions, offsets, RANGES, steps=1234)
    assert final["object_position"] == positions
    assert final["box_offset"] == offsets
    assert final["in_box"] == {"green_block": True, "blue_block": False}
    assert final["all_in_box"] is False
    assert final["steps"] == 1234
    json.dumps(final)


def test_final_record_all_in_box_when_every_block_inside() -> None:
    offsets = {"a": INSIDE, "b": [0.1, -0.05, 0.02]}
    final = writer_module.final_record({"a": [0, 0, 0], "b": [0, 0, 0]}, offsets, RANGES, steps=7)
    assert final["all_in_box"] is True


def test_final_record_without_box_ranges_omits_in_box() -> None:
    final = writer_module.final_record({"a": [1.0, 2.0, 3.0]}, None, None, steps=5)
    assert final == {"object_position": {"a": [1.0, 2.0, 3.0]}, "steps": 5}
    final = writer_module.final_record({"a": [1.0, 2.0, 3.0]}, {"a": INSIDE}, None, steps=5)
    assert "in_box" not in final and "all_in_box" not in final


def _write(path: Path, final: dict | None) -> Path:
    log = writer_module.RolloutLogWriter(path, {"eval_file": "eval/x.py", "eval_sha256": "0" * 64, "seed": 42})
    factors = {"object_position": {"green_block": [3.0, 0.8, 0.4]}}
    log.write_episode(0, "failed", factors, "pick up", final=final)
    log.write_episode(1, "succeeded", factors, "pick up")
    log.close()
    return path


def test_writer_adds_final_only_when_given(tmp_path: Path) -> None:
    final = writer_module.final_record({"green_block": [3.0, 0.8, 0.4]}, {"green_block": INSIDE}, RANGES, steps=99)
    lines = [json.loads(line) for line in _write(tmp_path / "run.jsonl", final).read_text().splitlines()]
    assert lines[1]["final"] == final
    assert "final" not in lines[2]


def test_reader_and_compare_input_ignore_final(tmp_path: Path) -> None:
    final = writer_module.final_record({"green_block": [3.0, 0.8, 0.4]}, {"green_block": INSIDE}, RANGES, steps=99)
    with_final = read_rollout_log(_write(tmp_path / "with.jsonl", final))
    without = read_rollout_log(_write(tmp_path / "without.jsonl", None))
    assert [(r.index, r.status, r.factors) for r in with_final.runs] == [(r.index, r.status, r.factors) for r in without.runs]
    assert (with_final.finished, with_final.successes) == (without.finished, without.successes) == (2, 1)


def test_rollout_reads_final_state_before_the_env_resets() -> None:
    source = (ROOT / "scripts" / "rollout.py").read_text()
    # The recorder hooks the env's own reset, so the state is read before IsaacLab resets a finished env.
    assert "env._reset_idx = reset_idx" in source
    assert source.index("self.capture(env_ids)") < source.index("return original(env_ids)")
    # Explicit round-start resets are not captured.
    assert '_rollout_explicit_reset", False)' in source
    # Installed once, armed after each round's reset and before stepping, and written with the episode.
    install = source.index("final_states = FinalStateRecorder(env, env_cfg)")
    arm = source.index("final_states.begin_round(batch)")
    reset = source.index("obs_dict, _ = reset_rollout_round(env, episodes_done)")
    step = source.index("env.step(actions)")
    assert install < reset < arm < step
    assert "final=final" in source
