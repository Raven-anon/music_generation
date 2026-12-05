from fractions import Fraction as F
import pytest

from melody_diffusion.encoding import (EncodingError, Event, decode_events, merge_ties,
    to_tokens, read_abc, windows, make_clip, validate_clip, decode_clip)
from melody_diffusion.data import encode_score

CFG={"pitch_min":48,"pitch_max":84,"default_tempo_bpm":100}
VOCAB=dict(pitch_min=48,pitch_max=84)


def e(a,b,p,t=None):
    return Event(F(a),F(b),p,t)


def test_same_pitch_reattacks_and_rest():
    t,flags,notes=to_tokens([e(0,1,60),e(1,2,60),e(3,4,60)],F(0),48,84)
    assert t[:16]==(14,1,1,1,14,1,1,1,0,0,0,0,14,1,1,1)
    assert decode_events(t,48)==notes==((0,4,60),(4,4,60),(12,4,60))


def test_tied_across_measure_and_across_clip():
    notes=merge_ties([e(3,4,62,"start"),e(4,5,62,"stop")])
    assert to_tokens(notes,F(0),48,84)[2]==((12,8,62),)
    _,flags,expected=to_tokens(notes,F(4),48,84)
    assert flags==("left_tie_truncated",) and expected==((0,4,62),)
    assert to_tokens([e(15,17,64)],F(0),48,84)[1]==("right_tie_truncated",)


@pytest.mark.parametrize("events,reason", [
    ([e(0,1,62,"start"),e(1,2,None),e(2,3,62,"stop")],"tie_interrupted"),
    ([e(0,1,62,"stop")],"orphan"),
    ([e(0,2,62),e(1,3,63)],"overlap"),
])
def test_bad_ties_and_overlap(events,reason):
    with pytest.raises(EncodingError,match=reason):
        merge_ties(events)


@pytest.mark.parametrize("events,reason", [
    ([],"no_onset"),([e(0,1,85)],"pitch_out_of_range"),
    ([e(0,1,47)],"pitch_out_of_range"),([e(0,F(1,3),62)],"off_grid"),
])
def test_window_rejections(events,reason):
    with pytest.raises(EncodingError,match=reason):
        to_tokens(events,F(0),48,84)


def test_orphan_hold():
    with pytest.raises(EncodingError,match="orphan_hold"):
        decode_events([0,1],48)


def test_pickup_and_complete_windows(tmp_path):
    raw="X:1\nT: Test\nM:4/4\nL:1/4\nK:C\nD | CDEF | G2z2 | GAGF | E4 |\n"
    f=tmp_path/"sample.abc"
    f.write_text(raw)
    from melody_diffusion.encoding import to_tokens
    w,rejections=windows(*read_abc(raw),CFG)
    assert len(w)==1 and w[0].start_bar==1 and not rejections
    assert "source_pickup_omitted" in w[0].flags
    assert w[0].source_events[0]==(0,4,60)
    clip=encode_score(f,CFG)[0]
    assert validate_clip(clip,VOCAB).ok
    assert len(clip["tokens"])==64 and decode_clip(clip).highestTime==16
    bad=dict(clip,onset_mask=[0]*64)
    assert not validate_clip(bad,VOCAB).ok
