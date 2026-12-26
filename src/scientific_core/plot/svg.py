"""Headless vector output. The display model, including explicit gaps, remains authoritative."""
from math import isfinite, log10
from xml.etree.ElementTree import Element, SubElement, tostring

from ..data.series import _check, _fraction
from ..ui_model import PlotViewport


def _num(v):
    if not isfinite(v):
        raise ValueError("Coordinate out of SVG range.")
    return format(v, ".12g") if v else "0"


def _xy(p):
    return _num(p[0]) + "," + _num(p[1])


def _trace(parent, points, mode):
    path = []
    first = True
    for i, p in enumerate(points):
        if not i % 1024:
            _check()
        if p is None:
            first = True
        elif mode in ("points", "point"):
            SubElement(parent, "circle", cx=_num(p[0]), cy=_num(p[1]), r=parent.get("stroke-width"),
                       fill=parent.get("stroke"))
        else:
            if mode == "step" and not first:
                path.append("H" + _num(p[0]) + "V" + _num(p[1]))
            else:
                path.append(("M" if first else "L") + _xy(p))
            first = False
    if path:
        if mode == "polygon":
            path.append("Z")
        SubElement(parent, "path", d=" ".join(path))


def _project(view, bounds, scale, graphic, point):
    if bounds is None:
        raise ValueError("Drawing over an empty plot requires explicit vertical limits.")
    x, y = graphic.transform.apply(point)
    a, b = bounds
    if scale == "log":
        if y <= 0:
            raise ValueError("Logarithmic drawing coordinates must be positive.")
        a, b, y = log10(a), log10(b), log10(y)
    return view.x(x), _fraction(y, b, a) * view.height


def _layer(panel, style):
    return SubElement(panel, "g", stroke=style.color, fill=style.fill or "none",
                      **{"stroke-width": _num(style.width), "stroke-linejoin": "round"})


def _graphic(panel, draw, data, view, bounds, scale):
    _check()
    style = draw.style
    layer = _layer(panel, style)

    def project(p):
        return _project(view, bounds, scale, draw, p)

    if data.kind == "mesh":
        for face in data.triangles:
            _trace(layer, (project(data.vertices[i]) for i in face), "polygon")
    elif data.kind != "text":
        _trace(layer, map(project, data.vertices), data.kind)
    if draw.label:
        x, y = project(data.vertices[0])
        SubElement(layer, "text", x=_num(x), y=_num(y), fill=style.color, stroke="none",
                   **{"font-size": _num(style.font_size)}).text = draw.label


def drawing(items, view):
    if type(view) is not PlotViewport or view.y_range is None:
        raise ValueError("Supply a 2D viewport with explicit vertical limits.")
    root = Element("svg", xmlns="http://www.w3.org/2000/svg",
                   viewBox=f"0 0 {_num(view.width)} {_num(view.height)}", overflow="hidden")
    for item in items:
        _graphic(root, item, item.geometry, view, view.y_range, "linear")
    return tostring(root, encoding="unicode")


def export(plan):
    repaint = plan.repaint
    frame = repaint.frame
    width, height = frame.viewport.width, frame.viewport.height
    w, h = _num(width), _num(height)
    root = Element("svg", xmlns="http://www.w3.org/2000/svg",
                   viewBox=f"-86 -14 {_num(width+130)} {_num(height+48)}",
                   **{"font-family": "sans-serif", "font-size": "11"})
    clip = SubElement(SubElement(root, "defs"), "clipPath", id="plot")
    SubElement(clip, "rect", width=w, height=h)
    SubElement(root, "rect", width=w, height=h, fill="#ffffff", stroke="#657384")
    grid = SubElement(root, "g", stroke="#e0e6eb")
    for x, val in frame.x_ticks:
        if frame.grid:
            SubElement(grid, "line", x1=_num(x), x2=_num(x), y1="0", y2=h)
        SubElement(root, "text", x=_num(x), y=_num(height+19),
                   **{"text-anchor": "middle"}).text = format(val, ".6g")
    for y, val in frame.y_ticks:
        if frame.grid:
            SubElement(grid, "line", x1="0", x2=w, y1=_num(y), y2=_num(y))
        SubElement(root, "text", x="-8", y=_num(y+4),
                   **{"text-anchor": "end"}).text = format(val, ".6g")
    panel = SubElement(root, "g", **{"clip-path": "url(#plot)"})
    for left, right in repaint.overlay.bands:
        SubElement(panel, "rect", x=_num(left), width=_num(right-left), height=h,
                   fill="#568aca", opacity=".15")
    for draw in plan.draws.values():
        _check()
        data = plan.resource(draw.resource)
        if draw.key[0] == "curve":
            _trace(_layer(panel, draw.style), data, draw.mode)
        else:
            _graphic(panel, draw, data, frame.viewport, frame.bounds, frame.scale)
    for x in repaint.overlay.markers:
        SubElement(panel, "line", x1=_num(x), x2=_num(x), y1="0", y2=h, stroke="#26364a")
    _check()
    return tostring(root, encoding="unicode")
