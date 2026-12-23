"""Exact frame access, and re-encoding with the source videos' own x264 settings."""

import re
import subprocess

import cv2
import numpy as np

from .download import path_for

GOP = 60  # every source clip starts a new closed group of pictures each 60 frames

# Read from the encoder's own note inside the MEVA r13 files.
SOURCE_SETTINGS = {
    "cabac": "0", "ref": "3", "deblock": "0:0:0", "me": "hex", "subme": "7", "trellis": "1",
    "8x8dct": "1", "bframes": "3", "b_pyramid": "2", "b_adapt": "1", "direct": "1",
    "weightb": "0", "open_gop": "0", "weightp": "0", "keyint": "60", "keyint_min": "6",
    "scenecut": "40", "rc_lookahead": "40", "rc": "crf", "mbtree": "1", "crf": "25.0",
    "qcomp": "0.60", "aq": "1:1.00",
}
X264 = "cabac=0:weightp=0:weightb=0:keyint=60:min-keyint=6:open-gop=0:scenecut=40:no-deblock=1"
ENCODE = ["-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-crf", "25",
          "-pix_fmt", "yuv420p", "-x264-params", X264]


def encoder_settings(data: bytes) -> dict[str, str]:
    """The x264 options written into a stream by the encoder."""
    note = re.search(rb"x264 - core .*?options: ([ -~]+)", data)
    if not note:
        raise ValueError("no x264 settings found in this stream")
    return dict(p.split("=", 1) for p in note[1].decode().split() if "=" in p)


def frames(clip: str, wanted):
    """Yields (frame number, BGR image) in order. Decodes from the start, so numbers are exact."""
    wanted = sorted(set(wanted))
    video = cv2.VideoCapture(str(path_for(clip)))
    if not video.isOpened():
        raise OSError(f"cannot open {clip}")
    at = 0
    try:
        for number in wanted:
            while at <= number:
                if not video.grab():
                    raise OSError(f"{clip}: video ends before frame {number}")
                at += 1
            ok, image = video.retrieve()
            if not ok:
                raise OSError(f"{clip}: cannot decode frame {number}")
            yield number, image
    finally:
        video.release()


def stretch(clip: str, start: int, n: int) -> list[np.ndarray]:
    """n consecutive frames, read from the keyframe before them so that numbers are exact."""
    before = start % GOP
    video = cv2.VideoCapture(str(path_for(clip)))
    video.set(cv2.CAP_PROP_POS_FRAMES, start - before)
    out = []
    for i in range(before + n):
        ok, image = video.read()
        if not ok:
            raise OSError(f"{clip}: cannot read frame {start - before + i}")
        if i >= before:
            out.append(image)
    video.release()
    return out


def window_at(clip: str, start: int) -> list[np.ndarray]:
    """One 60-frame window. Windows start on a source keyframe, so re-encoding lines up."""
    if start % GOP:
        raise ValueError("windows must start on a source keyframe")
    return stretch(clip, start, GOP)


def encode(images: list[np.ndarray], threads: int = 3) -> bytes:
    h, w = images[0].shape[:2]
    command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", "30", "-i", "-", *ENCODE, "-threads", str(threads), "-f", "h264", "-"]
    raw = b"".join(np.ascontiguousarray(i).tobytes() for i in images)
    return subprocess.run(command, input=raw, capture_output=True, check=True).stdout


def decode(stream: bytes, shape, keep, threads: int = 2) -> list[np.ndarray]:
    """Decodes the chosen frame numbers of an encoded window."""
    h, w = shape[:2]
    pick = "+".join(f"eq(n,{k})" for k in sorted(keep))
    command = ["ffmpeg", "-v", "error", "-threads", str(threads), "-f", "h264", "-i", "-",
               "-vf", f"select='{pick}'", "-fps_mode", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(command, input=stream, capture_output=True, check=True).stdout
    out = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(out) != len(set(keep)):
        raise OSError(f"expected {len(set(keep))} frames, decoded {len(out)}")
    return list(out)


def reencode(images: list[np.ndarray], keep) -> list[np.ndarray]:
    return decode(encode(images), images[0].shape, keep)
