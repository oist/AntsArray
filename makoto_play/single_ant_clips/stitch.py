"""One picture of a cup from the cameras that see it: geometry, fine alignment and seams.

A homography H takes camera px to board px (11 board px per mm). A cup that one camera sees whole is
drawn from that camera. A cup where several pictures meet is stitched:

- fit() measures, on the floor both cameras of a pair see, how far their pictures are apart, and
  gives every camera a small shift and a brightness factor. This takes up a floor that is higher or
  lower than the homographies assume, and the offsets some camera pairs have of their own.
- Composer mixes the cameras over a narrow band at the seams, and draws each ant from one camera
  only, so that an ant is never cut or doubled at a seam.
"""
import itertools
from collections import namedtuple

import cv2
import numpy as np

WIDTH, HEIGHT = 4024, 3036
MARGIN = 1.06            # half the window, in cup radii
FULL = 0.999             # share of the cup the chosen cameras must see
MIN_SHARE = 0.015        # a camera that sees less of the cup is not used
EDGE = 2                 # camera px left unused at the image border
BOX_PAD = 48             # camera px kept around the needed area: room for the fine shift
FEATHER_PX = 80          # camera px over which two cameras are mixed at a seam
FADE_PX = 30             # camera px over which a camera fades out towards its image border
ANT_INNER_MM = 6.0       # around the tag: drawn from one camera only
ANT_OUTER_MM = 8.5       # where the one-camera patch has faded back into the fixed seams
KEEP_PX = 16             # an ant keeps its camera while that camera sees it whole with this margin (camera px)
KEEP_SHARE = 0.9         # where no camera sees it whole: while its camera sees this share of what the best sees
MEASURE = 1200           # px of the window the shifts are measured on
SEARCH_MM = 1.3          # largest shift looked for
FLOOR = (0.42, 0.90)     # in cup radii: outside the water-pad holder, inside the wall
MIN_SCORE = 0.6          # a weaker match of the floor is not trusted (a ribbed floor matches itself one rib on)
ACCEPT_MM = 0.15         # pairs farther apart than this after the fine shifts are pointed out
GAIN = 0.5               # the fine shifts are kept only if they bring the worst pair below this share of before
MIN_PIXELS = 4000
BACKGROUND = 60

Fit = namedtuple("Fit", "shifts gains before after note")


class Window:
    """The square of the board around one cup that a clip shows."""

    def __init__(self, centre, radius, size, px_per_mm=11.0):
        self.centre = np.asarray(centre, float)
        self.radius, self.size, self.px_per_mm = float(radius), int(size), float(px_per_mm)
        self.half = self.radius * MARGIN
        self.scale = self.size / (2 * self.half)          # window px per board px

    def resized(self, size):
        return Window(self.centre, self.radius, size, self.px_per_mm)

    def board(self):
        axis = (np.arange(self.size) + 0.5) / self.scale - self.half
        xx, yy = np.meshgrid(axis + self.centre[0], axis + self.centre[1])
        return np.stack([xx, yy], axis=2)

    def to_canvas(self, board_xy):
        return (np.asarray(board_xy, float) - (self.centre - self.half)) * self.scale - 0.5

    def distance(self):
        """Of every window px from the cup centre, in cup radii."""
        board = self.board()
        return np.hypot(board[..., 0] - self.centre[0], board[..., 1] - self.centre[1]) / self.radius

    def mm(self, value):
        """A length in mm as window px."""
        return value * self.px_per_mm * self.scale


def source(window, matrix, shift=(0.0, 0.0)):
    """The camera px behind every window px; shift (board px) moves this camera's picture on the board."""
    board = window.board() - np.asarray(shift, float)
    found = cv2.perspectiveTransform(board, np.linalg.inv(matrix))
    return found[..., 0], found[..., 1]


def edge_distance(x, y):
    return np.minimum.reduce([x - EDGE, WIDTH - 1 - EDGE - x, y - EDGE, HEIGHT - 1 - EDGE - y])


def needed_cameras(window, matrices):
    """[(camera number, share of the cup it sees)]: as few cameras as show the whole cup."""
    small = window.resized(160)
    cup = small.distance() <= 1
    seen = {}
    for number, matrix in enumerate(matrices, 1):
        inside = (edge_distance(*source(small, matrix)) >= 0) & cup
        if inside.sum() >= MIN_SHARE * cup.sum():
            seen[number] = inside
    if not seen:
        raise ValueError("no camera sees this cup")
    chosen, covered = [], np.zeros_like(cup)
    while covered.sum() < FULL * cup.sum() and len(chosen) < len(seen):
        left = [n for n in seen if n not in {c[0] for c in chosen}]
        number = max(left, key=lambda n: int((seen[n] & ~covered).sum()))
        if not (seen[number] & ~covered).any():
            break
        chosen.append((number, float(seen[number].sum() / cup.sum())))
        covered |= seen[number]
    return chosen


class Camera:
    """One camera's part in a cup: the piece of its image to decode and how it lands on the window."""

    def __init__(self, number, matrix, window):
        self.number, self.matrix = number, np.asarray(matrix, float)
        x, y = source(window, self.matrix)
        inside = edge_distance(x, y) >= 0
        x0 = max(0, int(np.floor(x[inside].min())) - BOX_PAD) // 2 * 2
        y0 = max(0, int(np.floor(y[inside].min())) - BOX_PAD) // 2 * 2
        x1 = min(WIDTH, int(np.ceil(x[inside].max())) + BOX_PAD + 1)
        y1 = min(HEIGHT, int(np.ceil(y[inside].max())) + BOX_PAD + 1)
        self.box = (x0, y0, (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2)

    def maps(self, window, shift=(0.0, 0.0)):
        x, y = source(window, self.matrix, shift)
        x0, y0, w, h = self.box
        inside = (x >= x0 + 1) & (x <= x0 + w - 2) & (y >= y0 + 1) & (y <= y0 + h - 2)
        weight = np.where(inside, np.maximum(edge_distance(x, y), 0), 0)
        step = float(np.median(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1))))    # camera px per window px
        shrink = max(1, int(step))
        return dict(x=((x - x0 + 0.5) / shrink - 0.5).astype(np.float32),
                    y=((y - y0 + 0.5) / shrink - 0.5).astype(np.float32),
                    weight=weight.astype(np.float32), shrink=shrink)

    def warp(self, crop, maps):
        """The decoded piece as it lies on the window (averaged first where the window is coarser)."""
        shrink = maps["shrink"]
        if shrink > 1:
            h, w = crop.shape
            crop = cv2.resize(crop[:h - h % shrink, :w - w % shrink], (w // shrink, h // shrink),
                              interpolation=cv2.INTER_AREA)
        return cv2.remap(crop, maps["x"], maps["y"], cv2.INTER_LINEAR)


# ---------------------------------------------------------------- fine alignment


def highpass(image):
    return cv2.GaussianBlur(image, (0, 0), 1.5) - cv2.GaussianBlur(image, (0, 0), 6)


def vertex(before, peak, after):
    """Where a parabola through three neighbouring scores peaks, from the middle one."""
    bend = before - 2 * peak + after
    return 0.0 if bend >= 0 else float(np.clip(0.5 * (before - after) / bend, -0.5, 0.5))


def shared_floor(a, b, floor, pad):
    """The floor both pictures show, at least pad px inside both."""
    kernel = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)
    both = cv2.erode((a[1] & b[1]).astype(np.uint8), kernel, borderValue=0).astype(bool)
    return both & floor


def pair_shift(a, b, floor, search):
    """How far b's picture must move to lie on a's, in window px: (dx, dy, score), or None if not measurable."""
    core = shared_floor(a, b, floor, search + 24)
    if core.sum() < MIN_PIXELS:
        return None
    ys, xs = np.nonzero(core)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    big = highpass(a[0])[y0 - search:y1 + search, x0 - search:x1 + search]
    small = highpass(b[0])[y0:y1, x0:x1]
    score = cv2.matchTemplate(big, small, cv2.TM_CCORR_NORMED, mask=core[y0:y1, x0:x1].astype(np.float32))
    score = np.nan_to_num(score, nan=-1.0, posinf=-1.0, neginf=-1.0)
    _, best, _, (lx, ly) = cv2.minMaxLoc(score)
    if best < MIN_SCORE or lx in (0, 2 * search) or ly in (0, 2 * search):
        return None
    dx = lx - search + vertex(score[ly, lx - 1], best, score[ly, lx + 1])
    dy = ly - search + vertex(score[ly - 1, lx], best, score[ly + 1, lx])
    return dx, dy, float(best)


def spread(differences, count):
    """Values v with v[j] - v[i] = d for every measured pair (i, j), least squares, mean zero."""
    if not differences:
        return np.zeros((count,) + np.shape(next(iter(differences.values()), 0.0)))
    rows = np.zeros((len(differences), count))
    for row, (i, j) in enumerate(differences):
        rows[row, i], rows[row, j] = -1, 1
    wanted = np.array(list(differences.values()), float).reshape(len(differences), -1)
    solved = np.linalg.lstsq(rows, wanted, rcond=None)[0]
    return solved.reshape((count,) + np.shape(next(iter(differences.values()))))


def brightness(pictures, floor, pad):
    """log(a / b) of the floor both pictures show, for every pair that shares enough floor."""
    found = {}
    for i, j in itertools.combinations(range(len(pictures)), 2):
        core = shared_floor(pictures[i], pictures[j], floor, pad)
        if core.sum() >= MIN_PIXELS:
            levels = [max(float(np.median(pictures[k][0][core])), 1.0) for k in (i, j)]
            found[(i, j)] = float(np.log(levels[0] / levels[1]))
    return found


class Measure:
    """One frame of a cup laid out for measuring how far its cameras are apart on the floor.

    avoid: board xy of the ants in that frame; the floor around them is left out.
    """

    def __init__(self, crops, cameras, window, avoid=()):
        self.crops, self.cameras = crops, cameras
        self.numbers = [camera.number for camera in cameras]
        self.window = window.resized(MEASURE)
        self.search = int(round(self.window.mm(SEARCH_MM)))
        radii = self.window.distance()
        self.floor = (radii > FLOOR[0]) & (radii < FLOOR[1])
        board = self.window.board()
        for xy in avoid:
            self.floor &= np.hypot(board[..., 0] - xy[0], board[..., 1] - xy[1]) > ANT_OUTER_MM * window.px_per_mm

    def pictures(self, shifts):
        shown = []
        for camera, crop in zip(self.cameras, self.crops):
            maps = camera.maps(self.window, shifts.get(camera.number, (0.0, 0.0)))
            shown.append((camera.warp(crop, maps).astype(np.float32), maps["weight"] > 0))
        return shown

    def pairs(self, shown):
        """{(i, j): (dx, dy, score)} in px of the measuring window, for the pairs that can be measured."""
        found = {}
        for i, j in itertools.combinations(range(len(shown)), 2):
            shift = pair_shift(shown[i], shown[j], self.floor, self.search)
            if shift:
                found[(i, j)] = shift
        return found

    def report(self, found):
        return [dict(pair=(self.numbers[i], self.numbers[j]), score=round(s[2], 3),
                     mm=round(float(np.hypot(s[0], s[1]) / self.window.mm(1)), 4)) for (i, j), s in found.items()]


def apart(crops, cameras, window, shifts, avoid=()):
    """[{pair, mm, score}]: how far the cameras are apart on the floor in this frame, with these shifts."""
    if len(cameras) == 1:
        return []
    measure = Measure(crops, cameras, window, avoid)
    return measure.report(measure.pairs(measure.pictures(shifts)))


def loose(pairs, count):
    """Cameras (by index) that no measured pair ties to the largest group of cameras."""
    group = list(range(count))
    for i, j in pairs:
        joined, gone = group[i], group[j]
        group = [joined if g == gone else g for g in group]
    largest = max(set(group), key=group.count)
    return [k for k, g in enumerate(group) if g != largest]


def fit(crops, cameras, window, avoid=()):
    """Fine alignment of the cameras of one cup, from one frame.

    Returns Fit with shifts {camera: (dx, dy) board px}, gains {camera: factor}, how far the pairs
    are apart before and after as [{pair, mm, score}], and a note that says what could not be done.
    """
    numbers = [camera.number for camera in cameras]
    if len(cameras) == 1:
        return Fit({numbers[0]: (0.0, 0.0)}, {numbers[0]: 1.0}, [], [], "")
    measure = Measure(crops, cameras, window, avoid)
    before = measure.pairs(measure.pictures({}))
    shifts, notes = {n: (0.0, 0.0) for n in numbers}, []
    if before:
        moved = spread({pair: s[:2] for pair, s in before.items()}, len(cameras)) / measure.window.scale
        shifts = {n: (float(moved[k][0]), float(moved[k][1])) for k, n in enumerate(numbers)}
        alone = [numbers[k] for k in loose(before, len(cameras))]
        if alone:
            notes.append(f"camera(s) {alone} are not tied to the others by a measured pair: "
                         "against the others they stay where the homographies put them")
    else:
        notes.append("no pair of cameras could be measured on the floor they share: NOT aligned")
    shown = measure.pictures(shifts)
    after = measure.pairs(shown)
    lost = [(numbers[i], numbers[j]) for i, j in before if (i, j) not in after]
    apart = {tuple(pair["pair"]): pair["mm"] for pair in measure.report(before)}
    again = [(numbers[i], numbers[j]) for i, j in after if (i, j) in before]
    was = max((apart[pair] for pair in again), default=0.0)        # like for like: the pairs measured both times
    left = max((pair["mm"] for pair in measure.report(after)), default=0.0)
    if before and (not after or (left > ACCEPT_MM and left > GAIN * was)):
        # the pairs contradict each other, as on a floor with a repeating pattern: better no shift than a wrong one
        why = f"the cameras were still {left:.2f} mm apart" if after else "no pair could be measured again"
        notes.append(f"the fine alignment did not hold ({why}): NOT applied, "
                     "the cameras stay where the homographies put them")
        shifts = {n: (0.0, 0.0) for n in numbers}
        shown, after = measure.pictures(shifts), before
    else:
        if lost:
            worst = max(apart, key=apart.get)
            notes.append(f"pair(s) {lost} could not be measured again after the shift"
                         + (f"; {worst} was the pair farthest apart before ({apart[worst]:.2f} mm): a seam can show there"
                            if worst in lost else ""))
        if left > ACCEPT_MM:
            notes.append(f"after the fine alignment the cameras are still {left:.2f} mm apart on the floor "
                         f"({was:.2f} mm before): a seam can show")
    logs = spread(brightness(shown, measure.floor, 8), len(cameras))
    gains = {n: float(np.exp(logs[k])) for k, n in enumerate(numbers)}
    if not all(np.isfinite(gain) and gain > 0 for gain in gains.values()):
        gains = {n: 1.0 for n in numbers}
        notes.append("the brightness of the cameras could not be matched: left as it is")
    return Fit(shifts, gains, measure.report(before), measure.report(after), "; ".join(notes))


# ---------------------------------------------------------------- seams


def smooth(value):
    return value * value * (3 - 2 * value)


def grouped(ants, reach):
    """Ants closer together than reach, as groups: they must come from the same camera."""
    groups = []
    for ant in ants:
        near = [g for g in groups if any(np.hypot(ant[1][0] - o[1][0], ant[1][1] - o[1][1]) < reach for o in g)]
        merged = [ant] + [o for g in near for o in g]
        groups = [g for g in groups if not any(g is n for n in near)] + [merged]
    return groups


class Composer:
    """Mixes the cameras of one cup into its picture, frame by frame."""

    def __init__(self, cameras, window, fitted=None):
        self.cameras, self.window = cameras, window
        shifts = fitted.shifts if fitted else {}
        self.gains = [fitted.gains[c.number] if fitted else 1.0 for c in cameras]
        self.maps = [c.maps(window, shifts.get(c.number, (0.0, 0.0))) for c in cameras]
        self.edge = np.stack([m["weight"] for m in self.maps])
        top = self.edge.max(axis=0)
        soft = np.clip(1 - (top - self.edge) / FEATHER_PX, 0, 1) * np.clip(self.edge / FADE_PX, 0, 1)
        total = soft.sum(axis=0)
        self.static = np.divide(soft, total, out=np.zeros_like(soft), where=total > 0)
        self.covered = top > 0
        self.inner, self.outer = window.mm(ANT_INNER_MM), window.mm(ANT_OUTER_MM)
        self.yy, self.xx = np.mgrid[:window.size, :window.size].astype(np.float32)
        self.held = {}          # ant -> index of the camera it is drawn from

    def region(self, points):
        """(rows, columns) of the window that hold everything within reach of the points: the work is done there only."""
        reach, size = self.outer + 2, self.window.size
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return (slice(int(max(0, min(ys) - reach)), int(max(0, min(size, max(ys) + reach + 1)))),
                slice(int(max(0, min(xs) - reach)), int(max(0, min(size, max(xs) + reach + 1)))))

    def away(self, points, where):
        """How far every px of the region is from the nearest of the points."""
        return np.min([np.hypot(self.xx[where] - x, self.yy[where] - y) for x, y in points], axis=0)

    def margins(self, where, patch):
        """Per camera, how far inside its image the whole patch lies (camera px); 0 if not whole."""
        return [float(edge[where][patch].min()) if patch.any() else 0.0 for edge in self.edge]

    def choose(self, keys, where, patch):
        """The camera for the ants of one group, whose patch is the area they must be whole in."""
        margins = self.margins(where, patch)
        before = next((self.held[k] for k in keys if k in self.held), None)
        best = int(np.argmax(margins))
        if margins[best] > 0:
            if before is not None and margins[before] >= KEEP_PX:
                best = before
        else:               # no camera sees the patch whole: the one that sees most of it
            shares = [float((edge[where][patch] > 0).mean()) if patch.any() else 0.0 for edge in self.edge]
            best = int(np.argmax(shares))
            if before is not None and shares[before] >= KEEP_SHARE * shares[best]:
                best = before
        for key in keys:
            self.held[key] = best
        return best

    def mix(self, ants=()):
        """The share of every camera in every px: the fixed seams, moved away from the ants.

        ants: [(name, (x, y) in window px)].
        """
        if len(self.cameras) == 1 or not ants:
            return self.static
        weights = self.static.copy()
        parts = []
        for group in grouped(list(ants), 2 * self.outer):
            points = [xy for _, xy in group]
            where = self.region(points)
            if len(group) > 1 and max(self.margins(where, self.away(points, where) <= self.outer)) <= 0:
                # no camera sees these ants whole together: each from its own camera, a seam between them
                parts += [([name], [xy]) for name, xy in group]
            else:
                parts.append(([name for name, _ in group], points))
        for names, points in parts:
            where = self.region(points)
            away = self.away(points, where)
            camera = self.choose(names, where, away <= self.outer)
            patch = smooth(np.clip((self.outer - away) / (self.outer - self.inner), 0, 1)) * (self.edge[camera][where] > 0)
            weights[(slice(None), *where)] *= 1 - patch
            weights[(camera, *where)] += patch
        return weights

    def frame(self, crops, ants=()):
        weights = self.mix(ants)
        image = np.zeros((self.window.size, self.window.size), np.float32)
        for k, (camera, crop) in enumerate(zip(self.cameras, crops)):
            if weights[k].any():
                image += weights[k] * self.gains[k] * camera.warp(crop, self.maps[k])
        out = np.clip(image, 0, 255).astype(np.uint8)
        out[~self.covered] = BACKGROUND
        return out
