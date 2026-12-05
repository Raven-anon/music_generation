"""Prepare local comparison files and independently check MusicXML re-import."""
from argparse import ArgumentParser
from fractions import Fraction as F
from pathlib import Path
import csv
import tempfile

from melody_diffusion.encoding import decode_clip,decode_events
from . import load_split
from .prepare import iter_source,out_json


def independent_window(raw,bar_number):
    from music21 import converter,stream
    p=converter.parseData(raw,format="abc").parts[0]
    bars=list(p.getElementsByClass(stream.Measure))
    pickup=bool(bars[0].paddingLeft or F(bars[0].highestTime)<4)
    original_start=F(bars[bar_number-(0 if pickup else 1)].offset)
    end=original_start+16
    # Independent of encoding.merge_ties: let music21 consolidate the source score.
    notes=[]
    for n in p.stripTies().flatten().notes:
        a,b=F(n.offset), F(n.offset)+F(n.quarterLength)
        left,right=max(a,original_start),min(b,end)
        if left<right:
            notes.append(((left-original_start)*4,(right-left)*4,n.pitch.midi))
    return tuple(notes)


def verify(data_dir,keep_dir=None):
    from music21 import converter
    dataset=data_dir/"processed"/"clips.jsonl"
    rows=load_split(dataset,data_dir/"splits"/"split_v1.json","train")
    by_id={row["clip_id"]:row for row in rows}
    report=[]
    with (data_dir/"audits"/"music_review_pending.csv").open(newline="",encoding="utf-8") as f:
        manifest=list(csv.DictReader(f))
    if len(manifest)!=10 or len({r["piece_id"] for r in manifest})!=10:
        raise ValueError("expected ten distinct source works")
    if keep_dir is not None:
        keep_dir.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        for ref in manifest:
            c=by_id[ref["clip_id"]]
            source=Path(c["source_relpath"]).name
            raw=next(raw for pid,raw,*_ in iter_source(source,(data_dir/"raw"/source).read_bytes())
                     if pid==c["piece_id"])
            expected=decode_events(c["tokens"],48)
            original=independent_window(raw,c["start_bar"])
            if original!=expected:
                raise ValueError(f"source/token mismatch: {c['clip_id']}")
            dest=Path(tmp)/f"{c['clip_id']}.musicxml"
            decoded=decode_clip(c)
            decoded.write("musicxml",fp=dest)
            parsed=converter.parse(dest,forceSource=True).parts[0].stripTies().flatten()
            observed=tuple((F(n.offset)*4,F(n.quarterLength)*4,n.pitch.midi) for n in parsed.notes)
            if observed!=expected or parsed.highestTime!=16:
                raise ValueError(f"MusicXML roundtrip mismatch: {c['clip_id']}")
            if keep_dir is not None:
                relative=keep_dir/c["clip_id"]
                relative.mkdir()
                (relative/"source_work.abc").write_text(raw,encoding="utf-8")
                (relative/"decoded.musicxml").write_bytes(dest.read_bytes())
                decoded.write("midi",fp=relative/"decoded.mid")
            report.append(dict(clip_id=c["clip_id"],source_pitch_onset_duration_match=True,
                               musicxml_reimport_match=True,notes=len(observed),manual_score_audio="pending"))
    return dict(status="automated_comparison_only",checked=len(report),cases=report)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--private-preview-dir",type=Path)
    args=p.parse_args()
    result=verify(args.data_dir,args.private_preview_dir)
    out_json(args.data_dir/"audits"/"musicxml_reimport.json",result)
    print(f'{result["checked"]} source-alignment and MusicXML re-import checks passed; manual review pending.')


if __name__=="__main__":
    main()
