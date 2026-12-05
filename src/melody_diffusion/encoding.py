"""Strict 4/4 monophonic notation to onset/REST/HOLD encoding."""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
import math


class EncodingError(ValueError):
    pass


@dataclass(frozen=True)
class Event:
    start: F
    end: F
    pitch: int | None
    tie: str | None = None


@dataclass(frozen=True)
class Window:
    start_bar: int
    tokens: tuple[int, ...]
    flags: tuple[str, ...]
    tempo_bpm: float
    source_events: tuple[tuple[int,int,int], ...]


def read_abc(raw):
    from music21 import converter, stream, meter, note, tempo
    score=converter.parseData(raw, format="abc")
    if len(score.parts)!=1:
        raise EncodingError("not_single_part")
    part=score.parts[0]
    if any(x.ratioString!="4/4" for x in part.recurse().getElementsByClass(meter.TimeSignature)):
        raise EncodingError("meter_change_or_not_4_4")
    measures=list(part.getElementsByClass(stream.Measure))
    if not measures:
        raise EncodingError("no_measures")
    events=[]
    complete=[]
    pickup=bool(measures[0].paddingLeft or F(measures[0].highestTime)<4)
    for n,bar in enumerate(measures,start=0 if pickup else 1):
        start=F(bar.offset)
        if F(bar.highestTime)==4 and not bar.paddingLeft:
            complete.append((start,n))
        for obj in bar.recurse().notesAndRests:
            if not isinstance(obj,(note.Note,note.Rest)):
                raise EncodingError("polyphony_or_unsupported_note")
            if obj.duration.isGrace or obj.duration.tuplets:
                raise EncodingError("grace_or_tuplet")
            at=start+F(obj.getOffsetInHierarchy(bar))
            end=at+F(obj.quarterLength)
            if end<=at:
                raise EncodingError("nonpositive_duration")
            events.append(Event(at,end,None if obj.isRest else int(obj.pitch.midi),
                                obj.tie.type if obj.tie else None))
    tempi=[]
    for obj in part.recurse().getElementsByClass(tempo.MetronomeMark):
        bpm=obj.getQuarterBPM()
        if bpm is not None and math.isfinite(bpm) and bpm>0:
            tempi.append((F(obj.getOffsetInHierarchy(part)),float(bpm)))
    return merge_ties(events),complete,sorted(set(tempi)), pickup


def merge_ties(events):
    notes=[]
    cursor=None
    pending=False
    for event in sorted(events,key=lambda n:(n.start,n.end)):
        if event.end<=event.start or (cursor is not None and event.start<cursor):
            raise EncodingError("overlap_or_nonpositive_duration")
        if event.tie not in (None,"start","continue","stop"):
            raise EncodingError("unknown_tie")
        if event.pitch is None:
            if pending or event.tie:
                raise EncodingError("tie_interrupted_by_rest")
        elif event.tie in ("continue","stop"):
            if not pending or not notes or event.start!=notes[-1].end or event.pitch!=notes[-1].pitch:
                raise EncodingError("orphan_or_mismatched_tie")
            notes[-1]=Event(notes[-1].start,event.end,event.pitch)
        else:
            if pending:
                raise EncodingError("unterminated_tie")
            notes.append(Event(event.start,event.end,event.pitch))
        pending=event.tie in ("start","continue")
        cursor=event.end
    if pending:
        raise EncodingError("unterminated_tie")
    return tuple(notes)


def to_tokens(notes, start, pitch_min, pitch_max):
    tokens=[0]*64
    end=start+16
    reference=[]
    flags=set()
    last=0
    for n in notes:
        if n.start>=end or n.end<=start:
            continue
        if n.pitch is None or not pitch_min<=n.pitch<=pitch_max:
            raise EncodingError("pitch_out_of_range")
        a=4*(max(start,n.start)-start)
        b=4*(min(end,n.end)-start)
        if a.denominator!=1 or b.denominator!=1:
            raise EncodingError("off_grid")
        i,j=int(a),int(b)
        if i<last or i>=j:
            raise EncodingError("overlap_or_nonpositive_duration")
        if n.start<start: flags.add("left_tie_truncated")
        if n.end>end: flags.add("right_tie_truncated")
        tokens[i]=2+n.pitch-pitch_min
        tokens[i+1:j]=[1]*(j-i-1)
        reference.append((i,j-i,n.pitch))
        last=j
    if not reference:
        raise EncodingError("no_onset")
    assert tuple(reference)==decode_events(tokens,pitch_min)
    return tuple(tokens),tuple(sorted(flags)),tuple(reference)


def _runs(complete):
    group=[]
    for start,bar in complete:
        if group and (start!=group[-1][0]+4 or bar!=group[-1][1]+1):
            yield group
            group=[]
        group.append((start,bar))
    if group:
        yield group


def windows(notes,complete,tempi,pickup,config):
    accepted=[]
    rejected=Counter()
    for run in _runs(complete):
        for k in range(0,len(run)-3,4):
            start,bar=run[k]
            if any(start<at<start+16 for at,_ in tempi):
                rejected["tempo_change_within_window"]+=1
                continue
            prior=[qpm for at,qpm in tempi if at<=start]
            speed=prior[-1] if prior else config["default_tempo_bpm"]
            try:
                tokens,flags,reference=to_tokens(notes,start,config["pitch_min"],config["pitch_max"])
            except EncodingError as exc:
                rejected[str(exc)]+=1
                continue
            flags=sorted(set(flags)|({"source_pickup_omitted"} if pickup else set())|
                         ({"tempo_defaulted"} if not prior else set()))
            accepted.append(Window(bar,tokens,tuple(flags),speed,reference))
    return accepted,rejected


def decode_events(tokens,pitch_min):
    out=[]
    for i,x in enumerate(tokens):
        if x==1:
            if not out or sum(out[-1][:2])!=i:
                raise EncodingError("orphan_hold")
            start,dur,pitch=out[-1]
            out[-1]=(start,dur+1,pitch)
        elif x>=2:
            out.append((i,1,pitch_min+x-2))
    return tuple(out)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: tuple[str,...]


def validate_clip(clip,vocabulary):
    errors=[]
    if not isinstance(clip,dict):
        return ValidationResult(False,("clip",))
    tokens=clip.get("tokens")
    mask=clip.get("onset_mask")
    high=2+vocabulary["pitch_max"]-vocabulary["pitch_min"]
    if clip.get("schema_version")!="1.0" or any(clip.get(k)!=v for k,v in
            (("bars",4),("steps_per_quarter",4),("meter","4/4"))):
        errors.append("schema")
    for key in ("clip_id","piece_id","group_id","source_id","source_relpath"):
        if type(clip.get(key)) is not str or not clip.get(key):
            errors.append(key)
    if type(clip.get("start_bar")) is not int or clip["start_bar"]<1:
        errors.append("start_bar")
    for key,positive in (("tempo_bpm",True),("quantization_max_error_beats",False)):
        x=clip.get(key)
        if type(x) not in (int,float) or not math.isfinite(x) or (x<=0 if positive else x<0):
            errors.append(key)
    flags=clip.get("flags")
    if type(flags) is not list or any(type(v) is not str for v in flags):
        errors.append("flags")
    if type(tokens) is not list or len(tokens)!=64 or any(type(x) is not int or not 0<=x<=high for x in tokens):
        errors.append("tokens")
    else:
        if not any(x>=2 for x in tokens):
            errors.append("no_onset")
        try:
            decode_events(tokens,vocabulary["pitch_min"])
        except EncodingError as exc:
            errors.append(str(exc))
        if type(mask) is not list or any(type(x) is not bool for x in mask) or mask!=[x>=2 for x in tokens]:
            errors.append("onset_mask")
    return ValidationResult(not errors,tuple(errors))


def decode_clip(clip):
    from music21 import stream, meter, note, tempo
    loi=clip.get("pitch_min",48)
    result=stream.Score()
    part=stream.Part()
    result.insert(0,part)
    part.insert(0,meter.TimeSignature("4/4"))
    part.insert(0,tempo.MetronomeMark(number=clip["tempo_bpm"]))
    cursor=0
    for start,duration,pitch in decode_events(clip["tokens"],loi):
        if start>cursor:
            part.insert(F(cursor,4),note.Rest(quarterLength=F(start-cursor,4)))
        part.insert(F(start,4),note.Note(pitch,quarterLength=F(duration,4)))
        cursor=start+duration
    if cursor<64:
        part.insert(F(cursor,4),note.Rest(quarterLength=F(64-cursor,4)))
    return result


def encode_score(path,config):
    """Encode one 4/4 ABC tune from a single file. Collection provenance belongs to prepare."""
    from pathlib import Path
    path=Path(path)
    raw=path.read_text(encoding="utf-8-sig")
    import re
    if re.findall(r"(?m)^M:[ \t]*(.+?)[ \t]*$",raw)!=["4/4"]:
        raise EncodingError("not_one_explicit_4_4_tune")
    out,_=windows(*read_abc(raw),config)
    return [make_clip(w,path.stem,path.stem,path.stem,path.name) for w in out]


def make_clip(w,piece_id,group_id,source_id,source_relpath):
    return dict(schema_version="1.0",clip_id=f"{piece_id}_bar{w.start_bar:03}",piece_id=piece_id,
        group_id=group_id,source_id=source_id,source_relpath=source_relpath,start_bar=w.start_bar,
        bars=4,meter="4/4",steps_per_quarter=4,tempo_bpm=w.tempo_bpm,tokens=list(w.tokens),
        onset_mask=[v>=2 for v in w.tokens],quantization_max_error_beats=0.0,flags=list(w.flags))
