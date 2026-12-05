import hashlib
import json
import pytest

from melody_diffusion.data import load_split
from melody_diffusion.data.grouping import components,finger,shared_edges,split_groups,near_flags


def test_exact_transpose_and_timing():
    a=tuple((i,1,60+i%5) for i in range(14))
    b=tuple((i,d,p+3) for i,d,p in a)
    c=tuple((i,d+(i==5),p+3) for i,d,p in a)
    assert finger(a)==finger(b)
    assert finger(a,False)!=finger(b,False)
    assert finger(a)!=finger(c)
    assert components(("a","b","c"),shared_edges((i,finger(v)) for i,v in
           zip("abc",(a,b,c))))=={"a":"a","b":"a","c":"c"}


def test_stable_split_no_family_crossing():
    families=[f"g{i:03}" for i in range(120)]
    a=split_groups(families,20261128,10)
    assert a==split_groups(reversed(families),20261128,10)
    assert {k:len(v) for k,v in a.items()}==dict(train=84,validation=18,test=18)
    assert len(set(x for v in a.values() for x in v))==120
    with pytest.raises(ValueError,match="not enough"):
        split_groups(["only"],17,10)


def test_near_review_is_not_title_auto_merge():
    cats={"a":"one","b":"two","c":"three"}
    s=list(range(15))
    row=near_flags(cats,{"a":"same","b":"same","c":"other"},
                   {"a":s,"b":s[::-1],"c":s},cats)
    assert any(x["piece_a"]=="a" and x["piece_b"]=="b" and not x["same_component"] for x in row)
    assert any(x["piece_a"]=="a" and x["piece_b"]=="c" and x["score"]==1 for x in row)


def test_loader_requires_matching_hash_and_group(tmp_path):
    p,q=tmp_path/"clips.jsonl",tmp_path/"split.json"
    raw=b'{"clip_id":"c","group_id":"g"}\n'
    p.write_bytes(raw)
    q.write_text(json.dumps(dict(dataset_sha256=hashlib.sha256(raw).hexdigest(),
        splits={"train":{"clip_ids":["c"],"group_ids":["g"]}})))
    assert load_split(p,q,"train")==[dict(clip_id="c",group_id="g")]
    p.write_bytes(raw+b"\n")
    with pytest.raises(ValueError,match="checksum"):
        load_split(p,q,"train")


@pytest.mark.parametrize("conflict,expected", [
    (None,None),("group","group leakage"),("token","token-exact leakage"),
])
def test_audit_detects_reintroduced_leakage(tmp_path,conflict,expected):
    from melody_diffusion.data.audit import verify
    from melody_diffusion.data.prepare import PINS
    from melody_diffusion.encoding import Window,make_clip
    names=("train","validation")+("test",)*10
    rows=[]
    parts={k:dict(group_ids=[],clip_ids=[],piece_ids=[]) for k in set(names)}
    for i,space in enumerate(names):
        group="g0" if i==1 and conflict=="group" else f"g{i}"
        value=2 if i==1 and conflict=="token" else 2+i
        w=Window(1,(value,)+(1,)*3+(0,)*60,(),100.0,())
        row=make_clip(w,f"p{i}",group,"source","data/raw/test.abc")
        rows.append(row)
        for field,key in (("group_ids","group_id"),("clip_ids","clip_id"),("piece_ids","piece_id")):
            parts[space][field].append(row[key])
    p=tmp_path/"clips.jsonl"
    v=tmp_path/"vocabulary.json"
    q=tmp_path/"split.json"
    p.write_text("".join(json.dumps(row)+"\n" for row in rows))
    v.write_text(json.dumps(dict(pitch_min=48,pitch_max=84)))
    q.write_text(json.dumps(dict(schema_version="1.0",source_sha256=PINS,
        dataset_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        vocabulary_sha256=hashlib.sha256(v.read_bytes()).hexdigest(),splits=parts)))
    if expected:
        with pytest.raises(ValueError,match=expected):
            verify(p,q)
    else:
        assert verify(p,q)["checked_clip_count"]==12
