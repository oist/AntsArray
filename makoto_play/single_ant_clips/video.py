"""Frames of one camera by trigger-frame number, and the clip writer.

The recorder's MKV files have no index. The start is found by Matroska cluster (MatroskaSource of
tracking/single_ant/cup_video.py), ffmpeg decodes from the keyframe before it, and the time stamp of
every frame handed out is checked against the frame number asked for.
"""
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tracking.single_ant.cup_video import MatroskaSource  # noqa: E402

FPS = 24
WAIT_S = 60
ALARM = re.compile(rb"error|invalid|corrupt|conceal|missing|non-existing", re.I)
MAX_COMPLAINTS = 20


def find_video(block_dir, camera):
    """(path, number of frames, file stem) of one camera's video in a block folder."""
    found = sorted(Path(block_dir).glob(f"cam{camera:02d}_*.mkv"))
    if len(found) != 1:
        names = ", ".join(path.name for path in found) or "none"
        raise FileNotFoundError(f"expected one video of cam{camera:02d} in {block_dir}, found: {names}")
    notes = Path(str(found[0]) + ".diag.json")
    if not notes.exists():
        raise FileNotFoundError(f"no recorder notes for cam{camera:02d}: {notes}")
    said = json.loads(notes.read_text())
    frames = (said.get("capture") or {}).get("framesEmitted") or (said.get("recorder") or {}).get("framesEncoded")
    if not frames:      # notes written by hand after a recorder crash carry the encoder's count only
        raise ValueError(f"{notes.name} gives no number of frames (capture.framesEmitted or recorder.framesEncoded)")
    return found[0], int(frames), found[0].stem


def _closed(pipe):
    try:
        if pipe:
            pipe.close()
    except OSError:
        pass


class CameraFrames:
    """Frames first .. first + count - 1 of one video, cut to box (x0, y0, w, h), as grey images.

    After finish(), complaints holds what ffmpeg said about errors while decoding.
    """

    def __init__(self, path, n_frames, first, count, box, fps=FPS):
        self.name = Path(path).name
        if first < 0 or first + count > n_frames:
            raise ValueError(f"{self.name} ends at frame {n_frames - 1}; asked for {first}..{first + count - 1}")
        self.first, self.count, self.box, self.fps = int(first), int(count), box, fps
        source = MatroskaSource(path, fps, n_frames)
        key = source.keyframe(self.first)
        self.decoded_from = int(round(key["milliseconds"] * fps / 1000))
        x0, y0, w, h = box
        chain = f"select=gte(n\\,{self.first - self.decoded_from}),showinfo,crop={w}:{h}:{x0}:{y0}"
        self.stamps, self.complaints, self.feed_error = [], [], None
        self.process = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-v", "info", "-nostats", "-copyts", "-f", "matroska", "-i", "pipe:0",
             "-vf", chain, "-fps_mode", "passthrough", "-frames:v", str(self.count),
             "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        threading.Thread(target=self._feed, args=(source, key["offset"]), daemon=True).start()
        self.listener = threading.Thread(target=self._listen, daemon=True)
        self.listener.start()

    def _pipe(self, data):
        """Hand bytes to ffmpeg; False once it has stopped reading (it has its frames, or it died)."""
        try:
            self.process.stdin.write(data)
            return True
        except (OSError, ValueError):
            return False

    def _feed(self, source, offset):
        try:
            with source.path.open("rb") as file:
                file.seek(offset)
                going = self._pipe(source.prefix)
                while going:
                    data = file.read(1 << 20)
                    going = bool(data) and self._pipe(data)
        except OSError as error:        # the video could not be read: ffmpeg must not wait for more
            self.feed_error = error
        finally:
            _closed(self.process.stdin)

    def _listen(self):
        for line in self.process.stderr:
            found = re.search(rb"pts_time:([0-9.]+)", line)
            if found:
                self.stamps.append(float(found.group(1)))
            elif ALARM.search(line) and len(self.complaints) < MAX_COMPLAINTS:
                self.complaints.append(line.decode("utf-8", "replace").strip())

    def _stop(self):
        try:
            self.process.wait(timeout=WAIT_S)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.listener.join(timeout=WAIT_S)
        _closed(self.process.stderr)

    def _trouble(self):
        said = [f"reading the video failed: {self.feed_error}"] if self.feed_error else []
        return "; ".join(said + self.complaints[-3:])

    def read(self):
        _, _, w, h = self.box
        data = self.process.stdout.read(w * h)
        if len(data) < w * h:
            _closed(self.process.stdout)
            self._stop()
            raise ValueError(f"{self.name} gave fewer frames than asked for ({self._trouble() or 'ffmpeg said nothing'})")
        return np.frombuffer(data, np.uint8).reshape(h, w)

    def finish(self):
        """After the last read: stop, and check the time stamps of the frames handed out. Returns their number."""
        _closed(self.process.stdout)
        self._stop()
        if self.feed_error:
            raise ValueError(f"{self.name}: {self._trouble()}")
        frames = [int(round(stamp * self.fps)) for stamp in self.stamps[:self.count]]
        if frames != list(range(self.first, self.first + self.count)):
            raise ValueError(f"{self.name}: the frames read are not {self.first}..{self.first + self.count - 1}: "
                             f"{len(frames)} time stamps, the first {frames[:3]}")
        return len(frames)

    def close(self):
        """Give up: stop ffmpeg and let go of its pipes."""
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
            _closed(pipe)


class ClipWriter:
    """Grey frames into an H.264 mp4; the file gets its name only when it is complete."""

    def __init__(self, path, width, height=None, fps=FPS):
        self.path, self.width, self.height = Path(path), int(width), int(height or width)
        if self.width % 2 or self.height % 2:
            raise ValueError(f"width and height must be even, got {self.width} x {self.height}")
        self.part = self.path.with_name(self.path.stem + ".part.mp4")
        self.process = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
             "-s", f"{self.width}x{self.height}", "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-preset", "medium",
             "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.part)],
            stdin=subprocess.PIPE)

    def write(self, image):
        if image.shape != (self.height, self.width) or image.dtype != np.uint8:
            raise ValueError(f"a frame must be {self.width} x {self.height} grey, got {image.shape} {image.dtype}")
        try:
            self.process.stdin.write(image.tobytes())
        except OSError as error:
            raise RuntimeError(f"ffmpeg stopped while writing {self.path.name}: {error}") from None

    def close(self):
        _closed(self.process.stdin)
        if self.process.wait() != 0:
            self.part.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg could not write {self.path}")
        os.replace(self.part, self.path)

    def abort(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        _closed(self.process.stdin)
        self.part.unlink(missing_ok=True)
