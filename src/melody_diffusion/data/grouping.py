from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations
import hashlib
import random
import re
import unicodedata


def title_key(s):
    text=unicodedata.normalize("NFKD",s.casefold())
    return " ".join(re.findall(r"[^\W_]+","".join(c for c in text if not unicodedata.combining(c))))


def finger(entries,relative=True,minimum=12):
    """Timing plus pitch or relative pitch. Leading silence is not an identifier."""
    if len(entries)<minimum or len({p for _,_,p in entries})<4:
        return None
    t0,_,p0=entries[0]
    serial=";".join(f"{a-t0},{b},{p-(p0 if relative else 0)}" for a,b,p in entries)
    return hashlib.sha256(serial.encode("ascii")).hexdigest()


def shared_edges(pairs):
    buckets=defaultdict(set)
    for a,tag in pairs:
        if tag:
            buckets[tag].add(a)
    # Star edges preserve connected components without quadratic memory.
    return [(ids[0],item) for v in buckets.values() if len(v)>1
            for ids in [sorted(v)] for item in ids[1:]]


def components(ids,edges):
    parent={i:i for i in ids}
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for a,b in sorted(edges):
        g,h=sorted((find(a),find(b)))
        parent[h]=g
    return {i:find(i) for i in sorted(ids)}


def split_groups(groups,seed,min_test):
    groups=sorted(set(groups))
    random.Random(seed).shuffle(groups)
    n=len(groups)
    ntrain,nval=int(.70*n+.5),int(.15*n+.5)
    if n-ntrain-nval<min_test:
        raise ValueError("not enough independent test groups")
    return {"train":sorted(groups[:ntrain]),"validation":sorted(groups[ntrain:ntrain+nval]),
            "test":sorted(groups[ntrain+nval:])}


def intervals(notes):
    return tuple(b[2]-a[2] for a,b in zip(notes,notes[1:]))


def _shingles(seq,k=5):
    return {tuple(seq[i:i+k]) for i in range(len(seq)-k+1)}


def near_flags(catalog,titles,seq_by_id,group_by_id):
    """Review edges only; length and exact 5-interval overlaps limit search scope."""
    candidate=set()
    reason=defaultdict(set)
    by_title=defaultdict(list)
    for i,text in titles.items():
        if text:
            by_title[text].append(i)
    for ids in by_title.values():
        for a,b in combinations(sorted(ids),2):
            # Same title plus differing catalog identifiers is always reviewed.
            if catalog[a]!=catalog[b] or not catalog[a]:
                candidate.add((a,b))
                reason[a,b].add("same_title_different_catalog")
    gram={i:_shingles(s) for i,s in seq_by_id.items() if len(s)>=12}
    for a,b in combinations(sorted(gram),2):
        if group_by_id[a]==group_by_id[b]:
            continue
        sa,sb=seq_by_id[a],seq_by_id[b]
        if min(len(sa),len(sb))/max(len(sa),len(sb))<.72:
            continue
        inter=gram[a]&gram[b]
        if len(inter)<3 or len(inter)/min(len(gram[a]) or 1,len(gram[b]) or 1)<.45:
            continue
        candidate.add((a,b))
        reason[a,b].add("motif_similarity_candidate")
    out=[]
    for a,b in sorted(candidate):
        sa,sb=seq_by_id.get(a),seq_by_id.get(b)
        sim=None if sa is None or sb is None else round(max(
            SequenceMatcher(None,sa,sb,autojunk=False).ratio(),
            SequenceMatcher(None,sb,sa,autojunk=False).ratio()),4)
        same_title="same_title_different_catalog" in reason[a,b]
        if same_title or (sim is not None and sim>=.82):
            out.append(dict(piece_a=a,piece_b=b,reasons=sorted(reason[a,b]),score=sim,
                            same_component=group_by_id.get(a)==group_by_id.get(b),
                            light_screen_only=True))
    return out
