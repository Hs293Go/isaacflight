"""Shared GIF post-pass: ffmpeg palette + per-rectangle delta re-encode.

Pillow's writer stores every frame whole; for the mostly-static matplotlib figures
the viz scripts render (fixed camera, flat colours), re-encoding with a diff-mode
palette cuts the file 2-4x with no visible loss, and 128 colours is plenty for
matplotlib output. Skipped silently when ffmpeg is not installed.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess  # noqa: S404  (ffmpeg re-encode of our own render)


def delta_encode(gif_path: str, max_colors: int = 128) -> None:
    """Shrink the GIF in place; a silent no-op when ffmpeg is unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return
    src, tmp = Path(gif_path), Path(gif_path + ".opt")
    filt = (
        f"[0:v]split[a][b];[a]palettegen=stats_mode=diff:max_colors={max_colors}[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    res = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-f",
            "gif",
            "-filter_complex",
            filt,
            str(tmp),
        ],
        check=False,
    )
    if res.returncode == 0 and 0 < tmp.stat().st_size < src.stat().st_size:
        tmp.replace(src)
    else:
        tmp.unlink(missing_ok=True)
