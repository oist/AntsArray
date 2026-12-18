"""Tests of stitch.py: which cameras a cup needs, the fine alignment and the seams."""
import cv2
import numpy as np
import pytest

import stitch

SCALE = 0.3                      # board px per camera px
ORIGINS = [(0, 0), (1000, 0), (0, 750), (1000, 750)]
CORNER = (1103.0, 830.0)         # where the four pictures meet
INSIDE = (600.0, 450.0)          # wholly in camera 1
RADIUS = 330.0


def rig(errors=None):
    """Four cameras in a 2 x 2 grid whose pictures overlap in a cross; errors move a camera's believed place."""
    matrices = []
    for number, (ox, oy) in enumerate(ORIGINS, 1):
        dx, dy = (errors or {}).get(number, (0, 0))
        matrices.append(np.array([[SCALE, 0, ox + dx], [0, SCALE, oy + dy], [0, 0, 1.0]]))
    return np.stack(matrices)


def make_texture():
    """A floor: fine and coarse grain all over the board."""
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 1, (1700, 2300)).astype(np.float32)
    fine, coarse = cv2.GaussianBlur(noise, (0, 0), 2), cv2.GaussianBlur(noise, (0, 0), 12)
    return np.clip(128 + 40 * fine / fine.std() + 25 * coarse / coarse.std(), 0, 255).astype(np.uint8)


def true_pictures(floor):
    """What each camera really sees of the floor."""
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return [cv2.warpPerspective(floor, m, (stitch.WIDTH, stitch.HEIGHT), flags=flags) for m in rig()]


@pytest.fixture(scope="module")
def texture():
    return make_texture()


@pytest.fixture(scope="module")
def pictures(texture):
    return true_pictures(texture)


def set_up(pictures, centre, matrices, size=400, factors=None):
    window = stitch.Window(centre, RADIUS, size)
    cameras = [stitch.Camera(number, matrices[number - 1], window)
               for number, _ in stitch.needed_cameras(window, matrices)]
    crops = []
    for camera in cameras:
        x0, y0, w, h = camera.box
        crop = pictures[camera.number - 1][y0:y0 + h, x0:x0 + w]
        factor = (factors or {}).get(camera.number, 1.0)
        crops.append(np.clip(crop * factor, 0, 255).astype(np.uint8))
    return window, cameras, crops


def test_one_camera_is_used_when_it_sees_the_whole_cup():
    found = stitch.needed_cameras(stitch.Window(INSIDE, RADIUS, 400), rig())

    assert [number for number, _ in found] == [1]
    assert found[0][1] == pytest.approx(1.0)


def test_a_cup_where_four_pictures_meet_needs_all_four():
    found = stitch.needed_cameras(stitch.Window(CORNER, RADIUS, 400), rig())

    assert sorted(number for number, _ in found) == [1, 2, 3, 4]
    assert all(0.2 < share < 0.8 for _, share in found)


def test_a_cup_no_camera_sees_is_refused():
    with pytest.raises(ValueError, match="no camera"):
        stitch.needed_cameras(stitch.Window((9000.0, 9000.0), RADIUS, 400), rig())


def test_the_crop_holds_every_pixel_the_window_needs(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())

    for camera in cameras:
        x0, y0, w, h = camera.box
        maps = camera.maps(window)
        seen = maps["weight"] > 0
        assert w % 2 == 0 and h % 2 == 0
        assert 0 <= x0 and x0 + w <= stitch.WIDTH and 0 <= y0 and y0 + h <= stitch.HEIGHT
        assert maps["x"][seen].min() >= 0 and maps["y"][seen].min() >= 0
        assert maps["x"][seen].max() * maps["shrink"] <= w and maps["y"][seen].max() * maps["shrink"] <= h


def test_the_stitched_cup_shows_the_board(texture, pictures):
    window, cameras, crops = set_up(pictures, CORNER, rig())
    board = window.board().astype(np.float32)
    truth = cv2.remap(texture, board[..., 0], board[..., 1], cv2.INTER_LINEAR)

    image = stitch.Composer(cameras, window).frame(crops)

    cup = window.distance() <= 1
    assert np.abs(image[cup].astype(float) - truth[cup]).mean() < 4


def test_fine_alignment_finds_how_far_each_camera_is_off(pictures):
    errors = {1: (3.0, -2.0), 2: (-2.0, 1.0), 3: (0.0, 4.0), 4: (1.0, -3.0)}
    window, cameras, crops = set_up(pictures, CORNER, rig(errors))

    found = stitch.fit(crops, cameras, window)

    mean = np.mean(list(errors.values()), axis=0)
    for number, error in errors.items():
        assert found.shifts[number] == pytest.approx(mean - np.array(error), abs=0.2)
    assert len(found.before) == 4 and len(found.after) == 4
    assert max(pair["mm"] for pair in found.before) > 0.3
    assert max(pair["mm"] for pair in found.after) < 0.03


def test_fine_alignment_leaves_well_placed_cameras_alone(pictures):
    window, cameras, crops = set_up(pictures, CORNER, rig())

    found = stitch.fit(crops, cameras, window)

    assert all(np.hypot(*shift) < 0.1 for shift in found.shifts.values())


def test_fine_alignment_evens_out_the_brightness(pictures):
    factors = {1: 1.0, 2: 0.8, 3: 1.1, 4: 0.9}
    window, cameras, crops = set_up(pictures, CORNER, rig(), factors=factors)

    found = stitch.fit(crops, cameras, window)

    evened = [found.gains[number] * factor for number, factor in factors.items()]
    assert max(evened) / min(evened) < 1.02


def test_a_camera_that_shows_nothing_is_left_where_it_is_and_this_is_said(pictures):
    window, cameras, crops = set_up(pictures, CORNER, rig(), factors={2: 0.0})

    found = stitch.fit(crops, cameras, window)

    assert "[2]" in found.note and "not tied" in found.note
    assert found.shifts[2] == (0.0, 0.0)
    assert all(np.isfinite(gain) and gain > 0 for gain in found.gains.values())


def test_cameras_that_show_nothing_are_not_aligned_and_this_is_said(pictures):
    window, cameras, crops = set_up(pictures, CORNER, rig(), factors={1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})

    found = stitch.fit(crops, cameras, window)

    assert "NOT aligned" in found.note and found.before == []
    assert all(shift == (0.0, 0.0) for shift in found.shifts.values())
    assert all(gain == 1.0 for gain in found.gains.values())


def test_a_fine_alignment_that_does_not_hold_is_not_applied(pictures, monkeypatch):
    window, cameras, crops = set_up(pictures, CORNER, rig())
    monkeypatch.setattr(stitch, "pair_shift", lambda a, b, floor, search: (9.0, 0.0, 0.9))    # every pair "9 px off"

    found = stitch.fit(crops, cameras, window)

    assert all(shift == (0.0, 0.0) for shift in found.shifts.values())
    assert "did not hold" in found.note and "NOT applied" in found.note
    assert found.after == found.before


def test_a_pair_lost_after_the_shift_is_named_and_the_others_decide(pictures, monkeypatch):
    window, cameras, crops = set_up(pictures, CORNER, rig())
    calls = []

    def measured(a, b, floor, search):
        """Before: every pair 9 px apart, the first one 20 px. After: the first pair is gone, the rest agree."""
        calls.append(1)
        first = len(calls) % 6 == 1
        if len(calls) <= 6:
            return (20.0, 0.0, 0.9) if first else (9.0, 0.0, 0.9)
        return None if first else (0.5, 0.0, 0.9)

    monkeypatch.setattr(stitch, "pair_shift", measured)

    found = stitch.fit(crops, cameras, window)

    assert any(shift != (0.0, 0.0) for shift in found.shifts.values())
    assert "could not be measured again" in found.note and "farthest apart before" in found.note
    assert len(found.after) == len(found.before) - 1


def test_one_camera_needs_no_alignment(pictures):
    window, cameras, crops = set_up(pictures, INSIDE, rig())

    found = stitch.fit(crops, cameras, window)

    assert found.shifts == {1: (0.0, 0.0)} and found.gains == {1: 1.0}
    assert found.before == [] and found.after == [] and found.note == ""


def test_the_cameras_shares_add_up_to_one_and_fade_at_a_seam(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())

    composer = stitch.Composer(cameras, window)

    total = composer.static.sum(axis=0)
    assert np.allclose(total[composer.covered], 1, atol=1e-5)
    mixed = (composer.static > 0.05).sum(axis=0) > 1
    assert 0.02 < mixed[window.distance() <= 1].mean() < 0.6


def ant_at(window, dx_mm, dy_mm):
    return window.to_canvas(np.array(CORNER) + np.array([dx_mm, dy_mm]) * window.px_per_mm)


def test_an_ant_is_drawn_from_one_camera_only(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)
    x, y = ant_at(window, 3.0, 9.0)      # in the strip seen by cameras 3 and 4

    weights = composer.mix([("7", (x, y))])

    yy, xx = np.mgrid[:window.size, :window.size]
    body = np.hypot(xx - x, yy - y) <= composer.inner
    assert not ((composer.static[:, body] > 0.05).sum(axis=0) == 1).all()
    assert ((weights[:, body] > 0.999).sum(axis=0) == 1).all()
    assert len({int(k) for k in weights[:, body].argmax(axis=0)}) == 1
    assert np.allclose(weights.sum(axis=0)[composer.covered], 1, atol=1e-5)


def test_an_ant_keeps_its_camera_while_that_camera_still_sees_it_well(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    # both in the strip that cameras 3 and 4 see whole; the better camera changes between them
    left, right = ant_at(window, -0.55, 12.0), ant_at(window, 0.18, 12.0)

    walker = stitch.Composer(cameras, window)
    walker.mix([("7", left)])
    first = walker.held["7"]
    walker.mix([("7", right)])
    fresh = stitch.Composer(cameras, window)
    fresh.mix([("7", right)])

    assert walker.held["7"] == first
    assert fresh.held["7"] != first


def test_an_ant_changes_camera_when_its_camera_loses_it(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)

    composer.mix([("7", ant_at(window, -14.0, 14.0))])
    first = composer.held["7"]
    composer.mix([("7", ant_at(window, 20.0, 14.0))])

    assert composer.held["7"] != first


def test_two_ants_side_by_side_are_drawn_from_the_same_camera(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)

    alone = stitch.Composer(cameras, window)
    alone.mix([("7", ant_at(window, -0.55, 12.0))])

    composer.mix([("7", ant_at(window, -0.55, 12.0)), ("9", ant_at(window, 7.45, 12.0))])

    assert composer.held["7"] == composer.held["9"]
    assert composer.held["7"] != alone.held["7"]


def test_an_ant_no_camera_sees_whole_is_drawn_from_the_one_that_sees_most(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)

    weights = composer.mix([("7", ant_at(window, 0.0, 0.0))])     # where all four pictures end

    assert composer.held["7"] in range(len(cameras))
    assert np.allclose(weights.sum(axis=0)[composer.covered], 1, atol=1e-5)


def test_an_ant_where_the_pictures_end_does_not_flicker_between_cameras(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)

    composer.mix([("7", ant_at(window, 0.0, 0.0))])
    first = composer.held["7"]
    for dx, dy in [(0.3, 0.2), (-0.3, 0.2), (-0.3, -0.2), (0.3, -0.2)]:
        composer.mix([("7", ant_at(window, dx, dy))])
        assert composer.held["7"] == first


def test_two_close_ants_no_camera_sees_together_keep_their_own_cameras(pictures):
    window, cameras, _ = set_up(pictures, CORNER, rig())
    composer = stitch.Composer(cameras, window)
    left, right = ant_at(window, -6.4, 14.0), ant_at(window, 8.0, 14.0)      # 14.4 mm apart

    weights = composer.mix([("7", left), ("9", right)])

    assert composer.held["7"] != composer.held["9"]
    yy, xx = np.mgrid[:window.size, :window.size]
    for name, (x, y) in (("7", left), ("9", right)):
        body = np.hypot(xx - x, yy - y) <= composer.inner
        assert weights[composer.held[name]][body].min() > 0.95


def test_a_cup_in_one_camera_has_no_seam_to_move(pictures):
    window, cameras, crops = set_up(pictures, INSIDE, rig())
    composer = stitch.Composer(cameras, window)

    weights = composer.mix([("7", window.to_canvas(INSIDE))])

    assert weights is composer.static
    assert composer.frame(crops, [("7", window.to_canvas(INSIDE))]).shape == (400, 400)
