"""Validate manifests, legal tokens, split disjointness and covered fingerprint rules."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import json
import sys

from melody_diffusion.encoding import validate_clip,decode_events
from . import SPLITS,load_split
from .grouping import finger
from .prepare import PINS,digest,out_json


def verify(dataset_path,split_path):
    dataset_path,split_path=Path(dataset_path),Path(split_path)
    vocabulary_path=dataset_path.parent/"vocabulary.json"
    spec=json.loads(split_path.read_bytes())
    vocab_raw=vocabulary_path.read_bytes()
    vocab=json.loads(vocab_raw)
    if spec["vocabulary_sha256"]!=digest(vocab_raw):
        raise ValueError("vocabulary checksum mismatch")
    if spec.get("source_sha256")!=PINS:
        raise ValueError("source provenance does not match pins")
    if spec.get("schema_version")!="1.0" or set(spec["splits"])!=set(SPLITS):
        raise ValueError("schema/split names differ")
    clips,groups,pieces,relative,absolute=({} for _ in range(5))
    counts=defaultdict(dict)
    flags=Counter()
    for k in SPLITS:
        rows=load_split(dataset_path,split_path,k)
        observed_pieces={r["piece_id"] for r in rows}
        if not rows or observed_pieces!=set(spec["splits"][k]["piece_ids"]):
            raise ValueError("piece inventory mismatch")
        for r in rows:
            token_check=validate_clip(r,vocab)
            if not token_check.ok:
                raise ValueError(f"{r['clip_id']}: {token_check.errors}")
            key=r["clip_id"]
            if key in clips:
                raise ValueError("clip_id repeated across partitions")
            clips[key]=k
            notes=decode_events(r["tokens"],vocab["pitch_min"])
            checks=[(groups,r["group_id"],"group"),(pieces,r["piece_id"],"piece"),
                    (relative,finger(notes),"rich relative"),(absolute,tuple(r["tokens"]),"token-exact")]
            for seen,key,n in checks:
                if key is None:
                    continue
                if key in seen and seen[key]!=k:
                    raise ValueError(f"{n} leakage across partitions")
                seen[key]=k
            flags.update(r["flags"])
        counts[k]=dict(clips=len(rows),pieces=len(observed_pieces),groups=len({r["group_id"] for r in rows}))
    if len(clips)!=sum(1 for line in dataset_path.read_bytes().splitlines() if line):
        raise ValueError("unassigned dataset rows")
    if counts["test"]["groups"]<10:
        raise ValueError("test requires at least ten groups")
    return dict(status="draft_not_frozen",script_checks="passed",manual_score_audio_review="pending",
        dataset_sha256=spec["dataset_sha256"],vocabulary_sha256=spec["vocabulary_sha256"],
        sizes=dict(counts),flags=dict(flags),cross_partition=dict(clips=0,pieces=0,groups=0,
            token_exact=0,rich_relative_equal=0),checked_clip_count=len(clips),
        limits=["Only confirmed group identifiers and exact fingerprints are certified.",
                "Distant or unflagged near variants may exist."])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--split",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    report=verify(args.dataset,args.split)
    args.out.mkdir(exist_ok=True,parents=True)
    out_json(args.out/"acceptance.json",report)
    print(json.dumps(report,ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
