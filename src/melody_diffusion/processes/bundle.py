from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .core import ProcessConfig, build_process

SCHEMA_VERSION = "1.0"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    write_bytes(path, (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_config(path):
    import yaml

    values = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    return ProcessConfig(**values)


def vocabulary_shape(vocab):
    if not isinstance(vocab, dict):
        raise ValueError("vocabulary must be an object")
    if vocab.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        raise ValueError("unsupported vocabulary schema")
    low = vocab.get("pitch_min")
    high = vocab.get("pitch_max")
    if high is None and type(low) is int and type(vocab.get("K")) is int:
        high = low + vocab["K"] - 1
    if type(low) is not int or type(high) is not int or not 0 <= low <= high <= 127:
        raise ValueError("vocabulary must define a contiguous MIDI range with pitch_min and pitch_max or K")
    if vocab.get("K", high - low + 1) != high - low + 1:
        raise ValueError("K does not match the vocabulary range")
    if any(vocab.get(key, expected) != expected for key, expected in (("REST", 0), ("HOLD", 1))):
        raise ValueError("token IDs must use REST=0 and HOLD=1")
    if "synthetic" in vocab and type(vocab["synthetic"]) is not bool:
        raise ValueError("vocabulary synthetic flag must be boolean")
    return low, high, high - low + 1


def make_bundle(config_path, vocab_path, out):
    config_path, vocab_path, out = map(Path, (config_path, vocab_path, out))
    config = read_config(config_path)
    vocab = read_json(vocab_path)
    low, high, K = vocabulary_shape(vocab)
    process = build_process(config, K)
    worst_tv = float(process.terminal_tv.max())
    if worst_tv > config.terminal_tv_max:
        raise ValueError(f"{config.mechanism} T={config.T}: max terminal TV {worst_tv:.8g} exceeds "
                         f"{config.terminal_tv_max}; recalibrate the shared schedule")
    archive = io.BytesIO()
    np.savez_compressed(
        archive, Q=process.Q, Qbar=process.Qbar, beta=process.beta,
        terminal_prior=process.terminal_prior, terminal_tv=process.terminal_tv,
    )
    matrix_path = out / "matrices.npz"
    write_bytes(matrix_path, archive.getvalue())
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "config_sha256": sha256(config_path),
        "vocabulary_sha256": sha256(vocab_path),
        "synthetic": vocab.get("synthetic", False),
        "provisional": vocab.get("provisional", False),
        "pitch_min": low,
        "pitch_max": high,
        "K": K,
        "matrices_sha256": sha256(matrix_path),
        "terminal_tv_max_observed": worst_tv,
        "terminal_tv_worst_initial_midi": low + int(process.terminal_tv.argmax()),
        "convention": "Q[t, old_pitch_id, new_pitch_id]; Qbar[0] = Q[0] = identity",
        "dtype": "float64",
    }
    write_json(out / "metadata.json", metadata)
    return metadata


def load_bundle(directory):
    directory = Path(directory)
    metadata = read_json(directory / "metadata.json")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"unsupported bundle schema: {directory}")
    low, high, K = vocabulary_shape(metadata)
    process = build_process(metadata["config"], K)
    matrix_path = directory / "matrices.npz"
    if sha256(matrix_path) != metadata["matrices_sha256"]:
        raise ValueError(f"matrix checksum mismatch: {directory}")

    with np.load(matrix_path, allow_pickle=False) as arrays:
        for name in ("Q", "Qbar", "beta", "terminal_prior", "terminal_tv"):
            array = arrays[name]
            expected = getattr(process, name)
            if array.shape != expected.shape or array.dtype != np.float64:
                raise ValueError(f"invalid matrix shape or dtype for {name}: {directory}")
            # Float64 BLAS implementations can differ slightly across machines.
            if not np.allclose(array, expected, atol=1e-12, rtol=1e-12):
                raise ValueError(f"{name} does not match bundle config: {directory}")
    if not np.isclose(process.terminal_tv.max(), metadata["terminal_tv_max_observed"],
                      atol=1e-12, rtol=1e-12):
        raise ValueError(f"terminal TV metadata mismatch: {directory}")
    return process, metadata


def load_pair(root):
    pair = {}
    for name in ("uniform", "local"):
        process, metadata = load_bundle(Path(root) / name)
        if process.config.mechanism != name:
            raise ValueError(f"expected {name} process in {name}/")
        if process.terminal_tv.max() > process.config.terminal_tv_max:
            raise ValueError(f"{name} terminal distribution failed calibration")
        pair[name] = (process, metadata)
    uniform, u_meta = pair["uniform"]
    local, l_meta = pair["local"]
    if u_meta["vocabulary_sha256"] != l_meta["vocabulary_sha256"]:
        raise ValueError("both mechanisms must use the same vocabulary")
    if not np.array_equal(uniform.beta, local.beta):
        raise ValueError("both mechanisms must use the same beta schedule")
    if uniform.config.terminal_tv_max != local.config.terminal_tv_max:
        raise ValueError("both mechanisms must use the same terminal threshold")
    return pair
