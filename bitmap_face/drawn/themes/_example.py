"""Not a theme: two worked examples of the shapes of code a theme holds."""

from bitmap_face.drawn.kit import character, prop


@prop("example_lolly", replaces=("extras",))
def _lolly(cv, f, r):
    s = r.side()
    x, y = f.at(15.5 + 3 * s, 23)
    n = r.whole("size", 2, 4)
    ex, ey = x + s * (5 + n), y + r.whole("drop", -1, 3)
    cv.line([(x, y), (ex, ey)])
    cv.disc(ex, ey, n + 1.2, ink=0)
    cv.oval(ex, ey, n, n, fill=1 if r.chance("dark") else 0)


@character("example_egg")
def _egg(cv, f, r):
    rx, ry = 9 * (0.7 + 0.3 * f.sx), 14 * (0.7 + 0.3 * f.sy)
    cv.oval(f.cx, f.cy, rx, ry)
    gap = r.whole("gap", 3, 5)
    for s, open_ in ((-1, f.open_l), (1, f.open_r)):
        x, y = f.cx + s * gap + f.gaze_x, f.cy - 3 + f.gaze_y
        h = round(3 * open_)
        cv.box(x - 0.5, y - h / 2, x + 0.5, y + h / 2, fill=1)
    w = 3 + 2 * f.width
    y = f.cy + 5
    lip = [(f.cx - w, y - 2 * f.curve), (f.cx, y + f.curve), (f.cx + w, y - 2 * f.curve)]
    if f.open > 0.15:
        cv.oval(f.cx, y, w * 0.8, 1 + 3 * f.open, fill=1)
    else:
        cv.line(lip)
