"""Generate a private, reproducible A-role dataset draft (Essen ABC v1)."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile

from melody_diffusion.encoding import EncodingError, read_abc, windows, make_clip, validate_clip
from .grouping import components, shared_edges, title_key, finger, intervals, near_flags, split_groups


PREFIX={"erk5.abc":"L","erk10.abc":"E","erk20.abc":"E","boehme10.abc":"B"}
PINS={
"erk5.abc":"223bd3e856b4bf61611c9f128b23019bb0f85f87c2d9759cc650a91cdc5ce50a",
"erk10.abc":"17e8c80c24cd274d8b76ca62b07020caedb350f4417db11e8ba078208cfbd03e",
"erk20.abc":"318244ab4c90d54a8f8b33fbf8263dd4a5e4bebf982a10e12b83f63444e10ee5",
"boehme10.abc":"aed0d90d8ecb79a59599857474b02ba4cd880301d0ac2a7adb7ccc4add934cbb",
}
SOURCE_URL="https://github.com/cuthbertLab/music21/tree/v9.9.1/music21/corpus/essenFolksong"
LICENSE_URL="https://github.com/cuthbertLab/music21/blob/master/music21/corpus/essenFolksong/license.txt"


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n").encode()


def out_json(path,obj):
    path.write_bytes(json_bytes(obj))


def out_csv(path,rows):
    if not rows:
        raise ValueError("unexpected empty CSV")
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_config(path):
    import yaml
    cfg=yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    fixed={"schema_version":"1.0","pitch_min":48,"pitch_max":84,"bars":4,"steps_per_quarter":4,"meter":"4/4"}
    if any(cfg.get(k)!=v or type(cfg.get(k)) is not type(v) for k,v in fixed.items()):
        raise ValueError("this v1 draft fixes the vocabulary and geometry")
    if cfg.get("source_files")!=list(PINS):
        raise ValueError("the v1 source list is pinned")
    if type(cfg["seed"]) is not int or type(cfg["target_groups"]) is not int or not 80<=cfg["target_groups"]<=150:
        raise ValueError("invalid dataset size or seed")
    if type(cfg["min_test_groups"]) is not int or cfg["min_test_groups"]<10:
        raise ValueError("v1 requires at least ten test groups")
    speed=cfg["default_tempo_bpm"]
    if type(speed) not in (float,int) or not 0<speed<400:
        raise ValueError("invalid fallback tempo")
    return cfg


def iter_source(file,payload):
    records=re.split(r"(?m)(?=^X:[ \t]*\d+)",payload.decode("utf-8-sig"))[1:]
    for raw in records:
        idx=int(re.search(r"(?m)^X:[ \t]*(\d+)",raw)[1])
        family=re.findall(r"(?m)^N:[ \t]*("+PREFIX[file]+r"\d{4})[A-Z]*[ \t]*$",raw)
        title=re.findall(r"(?m)^T:[ \t]*(.*)$",raw)
        meters=re.findall(r"(?m)^M:[ \t]*(.+?)[ \t]*$",raw)
        yield f"{file[:-4]}_{idx:04}",raw,(title or [""])[0].strip(),(family[0] if len(family)==1 else None),meters


def extract(cfg,source,stage):
    import music21
    if music21.__version__!=cfg["parser_version"]:
        raise ValueError("music21 version does not match pinned parser")
    by_id,found,full,feat,metainfo={}, {}, {}, {}, {}
    manifests=[]
    rejections=Counter()
    filtered=Counter()
    for name in cfg["source_files"]:
        body=(source/name).read_bytes()
        if digest(body)!=PINS[name]:
            raise ValueError(f"source checksum mismatch: {name}")
        (stage/"raw"/name).write_bytes(body)
        manifests.append(dict(source_id=name[:-4], source_relpath=f"data/raw/{name}", source_url=SOURCE_URL,
            license_url=LICENSE_URL, retrieved_date="2026-12-03",sha256=PINS[name],redistribution="not reviewed; exclude music from shareable bundle"))
        for pid,raw,title,family,meters in iter_source(name,body):
            if pid in by_id:
                raise ValueError(f"duplicate source ID: {pid}")
            info=dict(piece_id=pid,source_id=name[:-4],source_relpath=f"data/raw/{name}",title=title,
                catalog_family=family or "",meter=",".join(meters),pickup="",accepted_windows=0,status="",reason="")
            by_id[pid]=info
            if meters!=["4/4"]:
                info.update(status="excluded",reason="meter_not_explicit_constant_4_4")
                continue
            filtered["header_4_4"]+=1
            metainfo[pid]=family
            try:
                notes,bars,tempi,pickup=read_abc(raw)
            except (EncodingError,ValueError,IndexError,TypeError) as ex:
                info.update(status="excluded",reason=f"parse_or_structure:{type(ex).__name__}:{str(ex)[:120]}")
                rejections[info["reason"]]+=1
                continue
            except music21.exceptions21.Music21Exception as ex:
                info.update(status="excluded",reason=f"parser:{type(ex).__name__}")
                rejections[info["reason"]]+=1
                continue
            seq=tuple((e.start,e.end-e.start,e.pitch) for e in notes)
            full[pid]=[finger(seq,True),finger(seq,False)]
            feat[pid]=intervals(seq)
            selected,counts=windows(notes,bars,tempi,pickup,cfg)
            rejections.update(counts)
            filtered["parsed_4_4"]+=1
            info.update(pickup=int(pickup),accepted_windows=len(selected))
            if not selected:
                info.update(status="excluded",reason="no_acceptable_four_bar_window")
                continue
            found[pid]=selected
    return by_id,found,full,feat,metainfo,manifests,rejections,filtered


def prepare(cfg,source,stage):
    for name in ("raw","manifests","processed","splits","audits"):
        (stage/name).mkdir()
    by_id,found,full,feat,catalog,sources,rejections,filtered=extract(cfg,source,stage)
    motif=[(p,("full_relative",h[0])) for p,h in full.items() if h[0]]
    id_edges=shared_edges(catalog.items())
    whole_edges=shared_edges(motif)
    clip_edges=shared_edges((p,("rich_window",f)) for p,v in found.items() for w in v
                            if (f:=finger(w.source_events)))
    exact_window_edges=shared_edges((p,w.tokens) for p,v in found.items() for w in v)
    components_by=components(catalog,id_edges+whole_edges+clip_edges+exact_window_edges)
    titles={p:title_key(by_id[p]["title"]) for p in catalog}
    review=near_flags(catalog,titles,feat,components_by)
    # For uncertain links, omit the full affected components in this draft, not only a single version.
    quarantine={components_by[p] for p,stem in catalog.items() if not stem}
    for row in review:
        if not row["same_component"]:
            quarantine.update((components_by[row["piece_a"]],components_by[row["piece_b"]]))
    by_group=defaultdict(list)
    for p in found:
        g=components_by[p]
        if g not in quarantine:
            by_group[g].append(p)
        else:
            by_id[p].update(status="quarantine",reason="unresolved_family_or_review_pair")
    choices=sorted(by_group)
    if len(choices)<cfg["target_groups"]:
        raise ValueError(f"insufficient retained groups: {len(choices)}")
    picked=sorted(random.Random(cfg["seed"]).sample(choices,cfg["target_groups"]))
    representative={}
    for g,ps in by_group.items():
        # Favor complete usable notation; never let a heavily duplicated family dominate.
        best=min(ps,key=lambda p:(-len(found[p]),p))
        for p in ps:
            if g not in picked:
                by_id[p].update(status="eligible_not_sampled",reason="fixed_seed_group_sample")
            elif p==best:
                representative[g]=p
                by_id[p].update(status="selected",reason="")
            else:
                by_id[p].update(status="excluded",reason="alternate_in_selected_family")
    cliprows, by_g=[],defaultdict(list)
    vocabulary=dict(schema_version="1.0",pitch_min=48,pitch_max=84,K=37,REST=0,HOLD=1,onset_start=2)
    for g in picked:
        pid=representative[g]
        name="essen_"+g
        seen=set()
        for w in found[pid]:
            # Repeated absolute four-bar content inside one work is stored just once.
            if w.tokens in seen:
                filtered["identical_windows_within_piece_removed"]+=1
                continue
            seen.add(w.tokens)
            info=by_id[pid]
            row=make_clip(w,pid,name,info["source_id"],info["source_relpath"])
            check=validate_clip(row,vocabulary)
            if not check.ok:
                raise ValueError(f"{row['clip_id']}: {check.errors}")
            cliprows.append(row)
            by_g[name].append(row)
    cliprows.sort(key=lambda r:r["clip_id"])
    raw=b"".join((json.dumps(c,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode() for c in cliprows)
    splits={}
    for k,groups in split_groups(by_g,cfg["seed"],cfg["min_test_groups"]).items():
        rows=[r for g in groups for r in by_g[g]]
        splits[k]=dict(group_ids=groups,clip_ids=sorted(r["clip_id"] for r in rows),
                       piece_ids=sorted({r["piece_id"] for r in rows}))
    # Keep human audition/notation review on training examples only.
    review_refs=[]
    review_groups=sorted(splits["train"]["group_ids"],key=lambda g:(
        -int(any("left_tie_truncated" in c["flags"] for c in by_g[g])),
        -int(any("source_pickup_omitted" in c["flags"] for c in by_g[g])),g))
    for g in review_groups[:10]:
        row=min(by_g[g],key=lambda c:(
            -int("left_tie_truncated" in c["flags"]),
            -int("right_tie_truncated" in c["flags"]),c["clip_id"]))
        review_refs.append(dict(clip_id=row["clip_id"],piece_id=row["piece_id"],
                    source_relpath=row["source_relpath"],start_bar=row["start_bar"],
                    source_score_status="pending",decoded_score_status="pending",audio_status="pending"))
    meta=dict(schema_version="1.0",status="draft_not_frozen",seed=cfg["seed"],dataset_sha256=digest(raw),
        vocabulary_sha256=digest(json_bytes(vocabulary)),source_sha256=PINS,splits=splits)
    (stage/"processed"/"clips.jsonl").write_bytes(raw)
    out_json(stage/"processed"/"vocabulary.json",vocabulary)
    out_json(stage/"splits"/"split_v1.json",meta)
    out_csv(stage/"manifests"/"sources.csv",sources)
    out_csv(stage/"manifests"/"pieces.csv",list(by_id.values()))
    out_json(stage/"audits"/"near_review.json",review)
    out_csv(stage/"audits"/"music_review_pending.csv",review_refs)
    bounds=[t+46 for c in cliprows for t in c["tokens"] if t>=2]
    result=dict(status="draft_not_frozen", python=sys.version.split()[0], music21=cfg["parser_version"],
        records_catalogued=len(by_id),candidate_families=len(set(x for x in catalog.values() if x)),
        eligible_groups_after_quarantine=len(by_group),selected_groups=len(picked),selected_clips=len(cliprows),
        near_review_pairs=len(review),quarantined_components=len(quarantine),
        quarantined_pieces=sum(components_by[p] in quarantine for p in found),
        group_partition_counts={k:len(v["group_ids"]) for k,v in splits.items()},
        clip_partition_counts={k:len(v["clip_ids"]) for k,v in splits.items()},
        exact_grouping_edges=dict(catalog=len(id_edges),whole_relative=len(whole_edges),rich_window_relative=len(clip_edges),absolute_window=len(exact_window_edges)),
        piece_statuses=dict(Counter(x["status"] for x in by_id.values())), chosen_pitch_range=[min(bounds),max(bounds)],
        filter_counts=dict(filtered), rejections=dict(rejections))
    out_json(stage/"audits"/"prepare_summary.json",result)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--source-dir",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    cfg=load_config(args.config)
    if args.source_dir is None:
        import music21
        args.source_dir=Path(music21.__file__).parent/"corpus"/"essenFolksong"
    out=(args.out or Path(cfg["out"])).absolute()
    if out.exists():
        p.error("output already exists; use a fresh directory to avoid overwriting data")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-a-",dir=out.parent) as tmp:
        stage=Path(tmp)/"data"
        stage.mkdir()
        result=prepare(cfg,args.source_dir,stage)
        shutil.move(str(stage),str(out))
    print(json.dumps(result,ensure_ascii=False,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
