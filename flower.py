"""The flower that grows in the samples band while a round is played.

One stage per answered question: an answer that matches what the majority of
the k neighbours would answer grows it, the opposite answer wilts it, and it
never goes below the first stage or above the full bloom.  Every stage is a
whole plant - stem, leaves and a flower - and only the bloom grows.  The
species comes from the class the neighbours are voting for, and each species
has its own drawn set of stages.  The bare stem appears only when the answers
have left the range the data covers; otherwise a flower is always there.  The
plant drawn in code from the first version stays as the fallback for a missing
sprite file.
"""
import math
import os

import pygame as pg

SS = 3             # supersample before the final scale down
STAGES = 4         # 0 = seed, 4 = full bloom
DURATION = 320     # ms of the grow / wilt move
GAP = 62           # the sample field starts this far right, so the plant keeps its own room
CX, BASE = 640, 797
SIZE = 214         # design-space square the plant is drawn inside
LAB_X, LAB_BASE, LAB_SIZE = 112, 211, 142
REVEAL_X, REVEAL_BASE, REVEAL_SIZE = 112, 220, 142
SPECIES = ('setosa', 'versicolor', 'virginica')
SPRITES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'flower')


# Real Iris anatomy, in two whorls: three narrow petals stand up inside, three
# wider sepals hang down outside.  The proportions come from the class means of
# the dataset (petal 1.46/0.25, 4.26/1.33, 5.55/2.03 cm and sepal 5.0/3.4,
# 5.9/2.8, 6.6/3.0 cm for setosa, versicolor, virginica), scaled so versicolor
# is 1.0: the class changes both whorls, never the count.
SHAPES = (
    {'stem': 0.86, 'petal': (0.40, 0.42), 'sepal': (0.84, 1.23), 'droop': 1.16},  # setosa
    {'stem': 0.94, 'petal': (1.00, 1.00), 'sepal': (1.00, 1.00), 'droop': 1.00},  # versicolor
    {'stem': 1.00, 'petal': (1.30, 1.53), 'sepal': (1.11, 1.07), 'droop': 0.94},  # virginica
)

_cache = {}


def _rgb(col):
    if isinstance(col, str):
        col = pg.Color(col)
    return (col[0], col[1], col[2])


def _lerp(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def _shade(col, f):
    return tuple(max(0, min(255, int(v * f))) for v in col)


def _pts(points):
    return [(int(round(x)), int(round(y))) for x, y in points]


def _petal(surf, base, angle, length, width, col, slices=44, sharp=0.62, tip=0.0, deep=0.45, glow=0.30):
    """One petal from base along angle: dark at the base, brighter at the tip."""
    a = math.radians(angle)
    ca, sa = math.cos(a), math.sin(a)
    dark, mid = _shade(col, deep), col
    light = _lerp(mid, (255, 255, 255), glow)
    for i in range(slices):
        t0, t1 = i / slices, (i + 1) / slices
        tm = (t0 + t1) / 2
        c = _lerp(dark, mid, tm / 0.45) if tm < 0.45 else _lerp(mid, light, (tm - 0.45) / 0.55)
        w0 = width * (math.sin(math.pi * t0) ** sharp) * (1.0 - tip * t0)
        w1 = width * (math.sin(math.pi * t1) ** sharp) * (1.0 - tip * t1)
        quad = [(t0 * length, -w0 / 2), (t1 * length, -w1 / 2), (t1 * length, w1 / 2), (t0 * length, w0 / 2)]
        pg.draw.polygon(surf, c, _pts([(base[0] + x * ca - y * sa, base[1] + x * sa + y * ca) for x, y in quad]))
    pg.draw.line(surf, _shade(col, 0.72), _pts([base])[0],
                 _pts([(base[0] + length * 0.92 * ca, base[1] + length * 0.92 * sa)])[0],
                 max(1, int(width * 0.028)))


def _leaf(surf, base, angle, length, width, col):
    _petal(surf, base, angle, length, width, col, slices=30, sharp=0.72)
    a = math.radians(angle)
    pg.draw.line(surf, _shade(col, 0.55), _pts([base])[0],
                 _pts([(base[0] + length * 0.95 * math.cos(a), base[1] + length * 0.95 * math.sin(a))])[0],
                 max(1, int(width * 0.05)))


def _bloom(surf, top, colour, k, shape, open_):
    """Outer whorl: three wide sepals hanging down.  Inner whorl: three narrow petals standing up."""
    lighter = _lerp(colour, (255, 255, 255), 0.34)
    length, width = shape['sepal']
    for i in range(3):
        angle = 90 + (i - 1) * 34 * shape['droop']
        _petal(surf, top, angle, length * (58 + 46 * open_) * k, width * (32 + 18 * open_) * k,
               lighter, sharp=0.55, tip=0.30, deep=0.78, glow=0.55)
    length, width = shape['petal']
    for i in range(3):
        angle = -90 + (i - 1) * 46
        _petal(surf, top, angle, length * (58 + 50 * open_) * k, width * (24 + 14 * open_) * k,
               _shade(colour, 0.92), sharp=0.5, deep=0.40, glow=0.20)
    r = (10 + 7 * open_) * k
    pg.draw.ellipse(surf, (214, 164, 58),
                    pg.Rect(int(top[0] - r), int(top[1] - r * 0.9), int(2 * r), int(1.8 * r)))
    pg.draw.ellipse(surf, (238, 198, 96),
                    pg.Rect(int(top[0] - r * 0.58), int(top[1] - r * 0.55), int(1.16 * r), int(1.1 * r)))


def render(stage, colour, size, shape=1):
    """The plant for one stage, class shape and square pixel size, cached."""
    key = (stage, colour, size, shape)
    if key in _cache:
        return _cache[key]
    colour = _rgb(colour)
    spec = SHAPES[shape]
    W = size * SS
    k = W / 520.0
    surf = pg.Surface((W, W), pg.SRCALPHA)
    cx, base_y = W / 2, W * 0.965

    # shadow on the floor, drawn first so the plant stands on it
    sw, sh = max(2, int(140 * k)), max(2, int(40 * k))
    soft = pg.Surface((max(2, sw // 8), max(2, sh // 8)), pg.SRCALPHA)
    pg.draw.ellipse(soft, (0, 0, 0, 80), soft.get_rect())
    soft = pg.transform.smoothscale(soft, (max(2, sw // 2), max(2, sh // 2)))
    surf.blit(pg.transform.smoothscale(soft, (sw, sh)), (int(cx - sw / 2), int(base_y - 26 * k)))

    stem_h = [190, 235, 275, 305, 330][stage] * k * spec['stem']
    stem_w = [9, 10, 11, 12, 13][stage] * k
    left, right = [], []
    for i in range(29):
        t = i / 28.0
        x = cx + math.sin(t * 2.0) * 10 * k * t
        y = base_y - t * stem_h
        w = stem_w * (1.0 - 0.45 * t)
        left.append((x - w / 2, y))
        right.append((x + w / 2, y))
    pg.draw.polygon(surf, (38, 110, 52), _pts(left + right[::-1]))
    pg.draw.polygon(surf, (58, 142, 68),
                    _pts([(p[0] - stem_w * 0.18, p[1]) for p in left] + [(p[0] - stem_w * 0.05, p[1]) for p in left[::-1]]))

    count = [3, 3, 4, 4, 4][stage]
    for i in range(count):
        t = (i + 1) / (count + 2.6)
        lx, ly = left[min(28, int(t * 28))]
        side = -1 if i % 2 == 0 else 1
        angle = (200 if side < 0 else -20) + (12 if side < 0 else -12) * i
        _leaf(surf, (lx, ly), angle, [66, 78, 88, 96, 104][stage] * k, [28, 32, 34, 37, 40][stage] * k, (46, 132, 58))

    top = (cx + math.sin(2.0) * 10 * k, base_y - stem_h)
    _bloom(surf, top, colour, k, spec, [0.30, 0.46, 0.63, 0.82, 1.0][stage])

    out = pg.transform.smoothscale(surf, (size, size))
    _cache[key] = out
    return out


def _state(app):
    state = getattr(app, '_flower', None)
    if state is None:
        state = {'game': None, 'stage': 0, 'prev': 0, 't0': 0, 'answered': 0}
        app._flower = state
    return state


def _restart(state, game):
    state['game'], state['stage'], state['prev'], state['t0'], state['answered'] = game, 0, 0, 0, 0


def answer(app, yes):
    """One answered question: grow when it matches the neighbours, wilt when it does not."""
    state = _state(app)
    if state['game'] is not app.game:
        _restart(state, app.game)
    feature, threshold, _ = app.manual_question() if app.round_mode == 'ask' else app.game.question()
    neighbours = app.current[2]
    above = sum(1 for i in neighbours if app.ds.train[i, feature] > threshold)
    agreed = (above * 2 >= len(neighbours)) == yes
    stage = min(STAGES, max(0, state['stage'] + (1 if agreed else -1)))
    state['answered'] = state.get('answered', 0) + 1
    if stage != state['stage']:
        state['prev'], state['stage'], state['t0'] = state['stage'], stage, pg.time.get_ticks()


def _bloom_metrics(stage, shape):
    """Centre of the flower plus the length and the width of one petal and one sepal."""
    spec = SHAPES[shape]
    kk = SIZE / 520.0
    open_ = [0, 0, 0, 0.5, 1.0][stage]
    cx = CX
    cy = BASE - [0, 150, 235, 300, 330][stage] * kk * spec['stem']
    return {
        'cx': cx, 'cy': cy,
        'plen': spec['petal'][0] * (58 + 50 * open_) * kk,
        'pwid': spec['petal'][1] * (24 + 14 * open_) * kk,
        'slen': spec['sepal'][0] * (58 + 46 * open_) * kk,
        'swid': spec['sepal'][1] * (32 + 18 * open_) * kk,
    }


def _sprite(shape, stage):
    """The drawn sprite for one species and stage, or None when it is not there."""
    key = ('img', shape, stage)
    if key not in _cache:
        try:
            name = os.path.join(SPRITES, '%s_%s.png' % (SPECIES[shape], stage))
            _cache[key] = pg.image.load(name).convert_alpha()
        except Exception:
            _cache[key] = None
    return _cache[key]


def _place(app, surface, scale, x, base, size=None, alpha=255, anchor=0.965):
    sx = app.p(1, 0)[0] - app.p(0, 0)[0]
    sy = app.p(0, 1)[1] - app.p(0, 0)[1]
    if size is None:
        w = max(1, int(round(surface.get_width() * scale * sx)))
        h = max(1, int(round(surface.get_height() * scale * sy)))
    else:
        w = max(1, int(round(size * scale * sx)))
        h = max(1, int(round(size * scale * sy)))
    if (w, h) != surface.get_size():
        surface = pg.transform.smoothscale(surface, (w, h))
    if alpha < 255:
        surface = surface.copy()
        surface.set_alpha(alpha)
    bx, by = app.p(x, base)
    app.canvas.blit(surface, (bx - w // 2, by - int(round(anchor * h))))


def _none_case(app, values):
    """True when every feature of the point sits outside the range the data covers.

    That is the one case with no flower: answers that leave the data completely
    behind say nothing about a species, so the plant stays a bare stem.
    """
    if values is None:
        return False
    try:
        lo, hi = app.ds.train.min(axis=0), app.ds.train.max(axis=0)
        vals = list(values)
        if len(vals) != len(lo):
            return False
        for i, v in enumerate(vals):
            if lo[i] <= v <= hi[i]:
                return False
        return True
    except Exception:
        return False


def paint(app, colours, accent):
    """Draw the flower on the samples band, between the dots and the flying ones."""
    state = _state(app)
    if state['game'] is not app.game:
        _restart(state, app.game)
    stage = state['stage']
    sx = app.p(1, 0)[0] - app.p(0, 0)[0]
    shape = int(app.current[0])
    bare = _none_case(app, app.game.estimate() if app.game is not None else None)
    art = _sprite(shape, 'none' if bare else stage)
    if art is not None:
        if not bare and state['t0'] and state['prev'] != stage:
            done = min(1.0, (pg.time.get_ticks() - state['t0']) / DURATION)
            done = 1 - (1 - done) ** 3
            was = _sprite(shape, state['prev'])
            if was is not None:
                _place(app, was, 1.0, CX, BASE, size=SIZE, alpha=int(round(255 * (1 - done))), anchor=1.0)
        _place(app, art, 1.0, CX, BASE, size=SIZE, anchor=1.0)
        return
    scale = 1.0
    if state['t0'] and state['prev'] != stage:
        done = min(1.0, (pg.time.get_ticks() - state['t0']) / DURATION)
        done = 1 - (1 - done) ** 3
        start = _height(state['prev']) / _height(stage)
        scale = start + (1.0 - start) * done
    _place(app, render(stage, colours[shape], max(8, int(round(SIZE * sx))), shape), scale, CX, BASE)


def paint_lab(app, colours):
    """The same flower on the comparison lab, standing on the panel edge under the title."""
    current = getattr(app, 'current', None)
    shape = int(current[0]) if current is not None else 0
    played = getattr(app, '_flower', None)
    # the stage he actually reached; a full bloom when he has not answered anything yet
    stage = played['stage'] if played and played.get('answered') else STAGES
    sx = app.p(1, 0)[0] - app.p(0, 0)[0]
    art = _sprite(shape, stage)
    if art is not None:
        _place(app, art, 1.0, LAB_X, LAB_BASE, size=LAB_SIZE, anchor=1.0)
    else:
        _place(app, render(stage, colours[shape], max(8, int(round(LAB_SIZE * sx))), shape), 1.0, LAB_X, LAB_BASE)


def paint_reveal(app, colours):
    """The same flower on the result page, standing on the left panel edge."""
    result = getattr(app, 'answer_result', None)
    current = getattr(app, 'current', None)
    shape = int(result[0]) if result else (int(current[0]) if current is not None else 0)
    played = getattr(app, '_flower', None)
    # the stage he reached; a full bloom when nothing was answered, as on the lab
    stage = played['stage'] if played and played.get('answered') else STAGES
    bare = _none_case(app, getattr(app, 'answer_input', None))
    sx = app.p(1, 0)[0] - app.p(0, 0)[0]
    art = _sprite(shape, 'none' if bare else stage)
    if art is not None:
        _place(app, art, 1.0, REVEAL_X, REVEAL_BASE, size=REVEAL_SIZE, anchor=1.0)
    else:
        _place(app, render(stage, colours[shape], max(8, int(round(REVEAL_SIZE * sx))), shape),
               1.0, REVEAL_X, REVEAL_BASE)


def _height(stage):
    return [0.16, 0.42, 0.62, 0.82, 1.0][stage]
