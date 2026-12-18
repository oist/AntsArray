"""Tests of video.py and tag_tracks.py."""
import json
import shutil
import subprocess

import h5py
import numpy as np
import pytest

import tag_tracks
import video

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
READ = np.dtype([("Frame", "<i4"), ("Instance", "<i4"), ("X", "<f4"), ("Y", "<f4"), ("Confidence", "<f4")])


# ---------------------------------------------------------------- video


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """120 frames of 64 x 48 px; frame n is a flat grey of luma 5 n, a keyframe every second."""
    folder = tmp_path_factory.mktemp("block")
    path = folder / "cam03_cam2_2026-01-01-00-00-00.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:size=64x48:rate=24,geq=lum='mod(N*5,256)'",
                    "-frames:v", "120", "-c:v", "libx264", "-g", "24", "-bf", "0", "-pix_fmt", "yuv420p", "-cluster_time_limit", "999", str(path)],
                   check=True)
    (folder / (path.name + ".diag.json")).write_text(json.dumps({"capture": {"framesEmitted": 120}}))
    return folder


def grey_of(frame):
    return (5 * frame % 256 - 16) * 255 / 219


@needs_ffmpeg
def test_the_video_of_a_camera_is_found_with_its_length(recording):
    path, n_frames, stem = video.find_video(recording, 3)

    assert path.name == "cam03_cam2_2026-01-01-00-00-00.mkv" and n_frames == 120
    assert stem == "cam03_cam2_2026-01-01-00-00-00"


def test_recorder_notes_written_by_hand_give_the_encoders_frame_count(tmp_path):
    (tmp_path / "cam09_cam0_x.mkv").write_bytes(b"")
    (tmp_path / "cam09_cam0_x.mkv.diag.json").write_text(json.dumps({"synthesized": True, "recorder": {"framesEncoded": 77}}))
    (tmp_path / "cam10_cam1_x.mkv").write_bytes(b"")
    (tmp_path / "cam10_cam1_x.mkv.diag.json").write_text(json.dumps({"context": {}}))

    assert video.find_video(tmp_path, 9)[1] == 77
    with pytest.raises(ValueError, match="no number of frames"):
        video.find_video(tmp_path, 10)


@needs_ffmpeg
def test_a_missing_camera_video_is_an_error(recording):
    with pytest.raises(FileNotFoundError, match="cam07"):
        video.find_video(recording, 7)


@needs_ffmpeg
def test_frames_are_read_by_their_number_and_cropped(recording):
    path, n_frames, _ = video.find_video(recording, 3)
    reader = video.CameraFrames(path, n_frames, first=31, count=5, box=(8, 4, 32, 20))

    frames = [reader.read() for _ in range(5)]
    checked = reader.finish()

    assert checked == 5
    assert all(frame.shape == (20, 32) for frame in frames)
    for offset, frame in enumerate(frames):
        assert frame.mean() == pytest.approx(grey_of(31 + offset), abs=4)


@needs_ffmpeg
def test_reading_past_the_end_of_the_video_is_an_error(recording):
    path, n_frames, _ = video.find_video(recording, 3)

    with pytest.raises(ValueError, match="ends at frame"):
        video.CameraFrames(path, n_frames, first=118, count=5, box=(0, 0, 64, 48))


@needs_ffmpeg
def test_the_clip_writer_writes_every_frame(tmp_path):
    out = tmp_path / "clip.mp4"
    writer = video.ClipWriter(out, 64)
    for value in range(12):
        writer.write(np.full((64, 64), value * 20, np.uint8))
    writer.close()

    counted = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                              "stream=nb_read_frames,width,height,codec_name", "-of", "json", str(out)],
                             check=True, capture_output=True, text=True)
    stream = json.loads(counted.stdout)["streams"][0]
    assert (stream["nb_read_frames"], stream["width"], stream["height"], stream["codec_name"]) == ("12", 64, 64, "h264")
    assert not list(tmp_path.glob("*.part*"))


# ---------------------------------------------------------------- ants


def write_reads(folder, stem, chunk, rows):
    with h5py.File(folder / f"{stem}_{chunk:03d}_aruco_tracks.h5", "w") as f:
        f.create_dataset("aruco_detections", data=np.array(rows, READ))


def test_the_chunk_length_comes_from_the_pipeline_state(tmp_path):
    state = {"chunking": {"chunk_sec": 1800, "videos": {"cam01_x": {"fps": 24.0, "frame_count": 99}}}}
    (tmp_path / "PIPELINE_STATE.json").write_text(json.dumps(state))

    assert tag_tracks.chunk_frames(tmp_path) == 43200


def test_tag_reads_are_taken_across_a_chunk_boundary_and_put_on_the_board(tmp_path):
    write_reads(tmp_path, "cam01_x", 0, [(97, 5, 10, 20, 1), (99, 5, 30, 40, 1)])
    write_reads(tmp_path, "cam01_x", 1, [(0, 5, 50, 60, 1), (3, 8, 70, 80, 1), (9, 5, 1, 1, 1)])
    double = np.diag([2.0, 2.0, 1.0])

    reads = tag_tracks.tag_reads(tmp_path, "cam01_x", double, first=98, count=6, per_chunk=100)

    assert reads.tolist() == [[1, 5, 60, 80], [2, 5, 100, 120], [5, 8, 140, 160]]


def test_a_missing_file_of_tag_reads_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="cam01_x_002_aruco_tracks.h5"):
        tag_tracks.tag_reads(tmp_path, "cam01_x", np.eye(3), first=250, count=10, per_chunk=100)


def test_an_ant_is_followed_through_the_frames_without_a_read():
    reads = np.array([[2, 5, 100, 100], [2, 5, 104, 100],      # two cameras in frame 2
                      [6, 5, 110, 120],
                      [4, 5, 900, 900],                         # the same ID in another cup
                      [3, 9, 100, 100]], float)

    found = tag_tracks.tracks(reads, [5, 7], centre=(100, 100), radius=50, count=8)

    assert found[7] is None
    assert found[5].seen == pytest.approx(2 / 8)
    assert found[5].read.tolist() == [False, False, True, False, False, False, True, False]
    assert found[5].gap.tolist() == [2, 1, 0, 1, 2, 1, 0, 1]
    assert found[5].xy[:3].tolist() == [[102, 100]] * 3            # held before the first read
    assert found[5].xy[4].tolist() == [106, 110]                   # half-way between the reads
    assert found[5].xy[6:].tolist() == [[110, 120]] * 2            # held after the last read


def test_the_path_walked_is_counted_per_second_and_small_jitter_is_not():
    still = np.zeros((48, 2))
    walk = np.c_[np.arange(72) * 0.25, np.zeros(72)]              # 6 mm per second for 3 s
    jitter = np.c_[np.tile([0.0, 0.2], 24), np.zeros(48)]
    xy = np.vstack([still, walk + still[-1], jitter + walk[-1]])

    paths = tag_tracks.paths(xy, fps=24, seconds=2)

    assert int(np.argmax(paths)) == 2
    assert paths[2] == pytest.approx(12, abs=0.5)
    assert paths[0] == 0 and paths[-1] == 0
    assert len(paths) == 7 - 2 + 1


def test_a_chunk_file_with_frames_beyond_the_chunk_length_is_refused(tmp_path):
    write_reads(tmp_path, "cam01_x", 0, [(150, 5, 1, 1, 1)])

    with pytest.raises(ValueError, match="chunk is not 100"):
        tag_tracks.tag_reads(tmp_path, "cam01_x", np.eye(3), first=0, count=10, per_chunk=100)


@needs_ffmpeg
def test_a_video_that_cannot_be_read_is_an_error_not_a_hang(monkeypatch, tmp_path):
    class Gone:
        prefix = b""

        def __init__(self, path, fps, n_frames):
            self.path = self

        def keyframe(self, frame):
            return dict(milliseconds=0, offset=0)

        def open(self, mode):
            raise OSError("the bucket is gone")

    monkeypatch.setattr(video, "MatroskaSource", Gone)
    reader = video.CameraFrames(tmp_path / "cam01_x.mkv", 100, first=0, count=3, box=(0, 0, 8, 8))

    with pytest.raises(ValueError, match="the bucket is gone"):
        reader.read()
