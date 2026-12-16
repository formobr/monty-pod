"""M8.t170: the spec's music.gain reaches the bed. It was declared but never read, so the creator's
"music: soft" and the brand's music.volume did nothing in the final (prod 06.12, kuchaev.ta)."""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from podagent import render


def _bed_chain(gain: float | None) -> str:
    a = render._AudioMix(voice_idx=0, bed_idx=1, clean="highpass=f=80", vln="loudnorm=I=-20", dur=6.0,
                         bed_gain=render.bed_level(gain))
    return next(c for c in render._audio_mix_chains(a) if c.startswith("[1:a]"))


def test_the_normal_bed_is_byte_identical_to_before() -> None:
    assert _bed_chain(0.09) == "[1:a]volume=1.0[bg0]"
    assert _bed_chain(None) == "[1:a]volume=1.0[bg0]"


def test_a_soft_bed_is_half_as_loud_before_the_duck() -> None:
    chains = render._audio_mix_chains(render._AudioMix(
        voice_idx=0, bed_idx=1, clean="c", vln="v", dur=6.0, bed_gain=render.bed_level(0.045)))
    assert chains[1] == "[1:a]volume=0.5[bg0]"
    assert chains[2].startswith("[bg0][vc2]sidechaincompress=threshold=0.06:")   # duck threshold unmoved


@pytest.mark.parametrize("gain, want", [(0.09, 1.0), (0.045, 0.5), (0.18, 2.0), (2.0, render._MUSIC_BED_MAX)])
def test_bed_level_is_relative_to_the_tuned_reference(gain, want) -> None:
    assert render.bed_level(gain) == want


def test_a_soft_spec_gain_reaches_the_final_graph_and_receipt(monkeypatch, tmp_path) -> None:
    """The seam: spec music.gain -> prepare -> assemble -> graph and receipt (deleting the wiring fails this)."""
    from test_receipt_audio_mix import _receipt, _spec
    spec = _spec(music=True, sfx=0, gain=0.045)
    row = _receipt(spec, monkeypatch, tmp_path)
    assert row["audio_mix"]["bed_lufs"] == pytest.approx(render._MUSIC_LUFS - 6.02, abs=0.01)


def test_the_receipt_reports_the_shifted_bed_target() -> None:
    a = render._AudioMix(voice_idx=0, bed_idx=1, clean="c", vln="v", dur=6.0, bed_gain=0.5)
    graph = ";".join(render._audio_mix_chains(a))
    assert render.audio_mix_facts(a, graph)["bed_lufs"] == pytest.approx(render._MUSIC_LUFS - 6.02, abs=0.01)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe not on PATH")
@pytest.mark.parametrize("mstart", [15.0, 19.0])
def test_a_cover_art_track_prerenders_an_exact_audio_only_bed(monkeypatch, tmp_path, mstart) -> None:
    """MISC-1186 (prod 2026-12-16): a track with an embedded cover picture made the bed pass loop that one
    frame forever (300 s timeout). The bed must be audio-only and exactly `dur` long, also when mstart + dur
    wraps past the track end (19 + 3 > 20)."""
    monkeypatch.setattr(render, "_AUDIO_PASS_WALL_S", 30)
    png = tmp_path / "cover.png"
    sine = tmp_path / "sine.mp3"
    quiet = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    subprocess.run([*quiet, "-f", "lavfi", "-i", "color=c=red:s=16x16", "-frames:v", "1", str(png)],
                   check=True, timeout=30)
    subprocess.run([*quiet, "-f", "lavfi", "-i", "sine=frequency=440:duration=20", "-i", str(png),
                    "-map", "0", "-map", "1", "-ac", "2", "-c:v", "png", "-disposition:v", "attached_pic",
                    str(sine)], check=True, timeout=30)
    work = tmp_path / "work"
    work.mkdir()
    bed = render._prerender_bed(sine, mstart, 3.0, work)
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json",
         str(bed)], check=True, capture_output=True, text=True, timeout=30).stdout)
    assert float(probe["format"]["duration"]) == pytest.approx(3.0, abs=0.05)
    assert [s["codec_type"] for s in probe["streams"]] == ["audio"]
