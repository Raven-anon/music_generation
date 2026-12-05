"""Data intake APIs owned by A."""
from pathlib import Path
import hashlib
import json

from melody_diffusion.encoding import encode_score,decode_clip,validate_clip

SPLITS=("train","validation","test")


def load_split(dataset_path,split_path,split_name):
    """List-backed Dataset for PyTorch or ordinary Python; leave conversion to the caller."""
    if split_name not in SPLITS:
        raise ValueError("unknown split")
    raw=Path(dataset_path).read_bytes()
    split=json.loads(Path(split_path).read_bytes())
    if hashlib.sha256(raw).hexdigest()!=split["dataset_sha256"]:
        raise ValueError("dataset/split checksum mismatch")
    all_clips=[json.loads(line) for line in raw.splitlines()]
    by_id={v["clip_id"]:v for v in all_clips}
    if len(by_id)!=len(all_clips):
        raise ValueError("duplicate clip_id")
    ids=split["splits"][split_name]["clip_ids"]
    if len(ids)!=len(set(ids)):
        raise ValueError("duplicate split clip_id")
    groups=set(split["splits"][split_name]["group_ids"])
    result=[by_id[x] for x in ids]
    if {v["group_id"] for v in result}!=groups:
        raise ValueError("split group_id mismatch")
    return result
