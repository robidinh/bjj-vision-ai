import shutil
import subprocess

import pandas as pd
import pytest

from bjjvision import inventory as inv


TECH = {"duration_s": 60.0, "fps": 30.0, "width": 1920, "height": 1080, "codec": "h264",
        "size_mb": 1.0}


def fake_probe(path):
    if path.name.startswith("bad"):
        raise RuntimeError("corrupt")
    return TECH


def test_scan_finds_videos_recursively_and_skips_bad(tmp_path, capsys):
    (tmp_path / "sub").mkdir()
    for name in ["a.mp4", "sub/b.MOV", "bad.mp4", "notes.txt"]:
        (tmp_path / name).write_bytes(b"x")
    df = inv.scan(tmp_path, fake_probe)
    assert df["file"].tolist() == ["a.mp4", "sub/b.MOV"]
    assert "skipped" in capsys.readouterr().err


def test_merge_keeps_manual_columns_and_flags_missing():
    scanned = pd.DataFrame([{"file": "a.mp4", **TECH}, {"file": "new.mp4", **TECH}])
    existing = inv.merge(pd.DataFrame([{"file": "a.mp4", **TECH},
                                       {"file": "gone.mp4", **TECH}]), None)
    existing.loc[existing["file"] == "a.mp4", "athlete"] = "me"
    existing.loc[existing["file"] == "gone.mp4", "permission"] = "yes"
    out = inv.merge(scanned, existing.astype(str)).set_index("file")
    assert out.loc["a.mp4", "athlete"] == "me"
    assert out.loc["new.mp4", "athlete"] == ""
    assert out.loc["gone.mp4", "permission"] == "yes"
    assert out["missing"].to_dict() == {"a.mp4": False, "gone.mp4": True, "new.mp4": False}
    assert list(out.reset_index().columns) == inv.COLUMNS


def test_rate():
    assert inv._rate("30000/1001") == 29.97
    assert inv._rate("0/0") is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_cli_on_real_video(tmp_path):
    clip = tmp_path / "videos" / "clip.mp4"
    clip.parent.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=duration=2:size=320x240:rate=25", str(clip)], check=True)
    out = tmp_path / "inv.csv"
    inv.main([str(clip.parent), "-o", str(out)])
    row = pd.read_csv(out).iloc[0]
    assert (row["file"], row["width"], row["height"], row["fps"]) == ("clip.mp4", 320, 240, 25)
    assert row["duration_s"] == pytest.approx(2, abs=0.1)
