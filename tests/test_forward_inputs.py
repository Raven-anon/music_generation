import json
from pathlib import Path

import pytest

from melody_diffusion.processes.bundle import read_json, sha256
from melody_diffusion.processes.forward import load_clips

FIXTURES = Path(__file__).resolve().parents[1] / "handoffs" / "B" / "fixtures"


def test_labelled_synthetic_inputs_and_hash_check(tmp_path):
    dataset = FIXTURES / "clips_synthetic.jsonl"
    manifest = read_json(FIXTURES / "split_synthetic.json")
    manifest["dataset_sha256"] = sha256(dataset)
    split = tmp_path / "split.json"
    split.write_text(json.dumps(manifest), encoding="utf-8")
    clips = load_clips(dataset, split, 5, True)
    assert {name: len(content) for name, content in clips.items()} == {
        "train": 3, "validation": 3, "test": 3,
    }
    with pytest.raises(ValueError, match="synthetic flag"):
        load_clips(dataset, split, 5, False)
    manifest["dataset_sha256"] = "0" * 64
    split.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_clips(dataset, split, 5, True)


def test_split_leakage_is_rejected(tmp_path):
    dataset = FIXTURES / "clips_synthetic.jsonl"
    manifest = read_json(FIXTURES / "split_synthetic.json")
    manifest["splits"]["test"] = manifest["splits"]["validation"]
    split = tmp_path / "split.json"
    split.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_clips(dataset, split, 5, True)
