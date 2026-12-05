"""Self-contained SVG figures for the benchmark (no plotting dependency).

Layout contract (enforced by tests/test_figures.py, the regression guard for
the clipping and overprinting an independent render check found at
commit 8149aa6):
- every text element is >= FONT_MIN px in a 760-wide viewBox, so figures stay
  legible at GitHub phone width (~390 px);
- every text element fits inside the canvas: estimated width
  (0.62 x font-size x characters) plus its anchor must stay within
  [0, 760] x [0, height] - long strings are shortened or split by callers,
  never clipped;
- no text overprints another text's row.
Builders are pure functions of their inputs - reruns are byte-identical.
"""
import os

VIEW_W = 760
FONT_MIN = 22
INK, SUB, GRID, AXIS = "#1d1d1f", "#6e6e73", "#e5e5ea", "#d2d2d7"
BLUE, ORANGE, GRAY, GREEN, RED = "#0a84ff", "#ff9f0a", "#8e8e93", "#30d158", "#ff453a"
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif"

# Short, canvas-safe bucket labels for the bucket figure (the German data
# values stay in the report tables; the figure needs widths that cannot
# collide at 160 px group spacing).
BUCKET_SHORT = {"< 1 Jahr": "<1 yr", "1 - 2 Jahre": "1-2 yrs",
                "3 - 5 Jahre": "3-5 yrs", "6 - 10 Jahre": "6-10 yrs",
                "11 - 25 Jahre": "11-25 yrs", "> 25 Jahre": ">25 yrs"}


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _text(x, y, s, size, fill=INK, anchor="start", weight="normal"):
    return ('<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" '
            'font-weight="%s" font-family="%s">%s</text>'
            % (x, y, size, fill, anchor, weight, FONT, _esc(s)))


def _svg(body, height):
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
            'width="%d" height="%d" role="img">\n%s\n</svg>\n'
            % (VIEW_W, height, VIEW_W, height, body))


def _eur(v):
    return "{:+,.0f}".format(v)


def _text_width(s, size):
    """The same estimate the bounds test enforces (0.62 x size x chars)."""
    return 0.62 * size * len(str(s))


def _tick_step(span):
    """Largest ladder step that keeps an axis at <= 6 tick labels."""
    for step in (5000, 10000, 20000, 25000, 50000, 100000, 200000, 250000, 500000):
        if span / step <= 6:
            return step
    return 500000


def _legend_row(parts, x, y, items):
    """One legend row, advancing by measured text width so items can never
    overprint each other. items: [(label, color, opacity)]"""
    lx = x
    for label, color, opacity in items:
        parts.append('<rect x="%.1f" y="%.1f" width="18" height="18" rx="4" '
                     'fill="%s" opacity="%.2f"/>' % (lx, y, color, opacity))
        parts.append(_text(lx + 26, y + 15, label, 22))
        lx += 26 + _text_width(label, 22) + 44
    return lx


def scatter_svg(points, out_path, title, subtitle, mae_labels):
    """points: {"formula": [(actual, pred), ...], "model": [(actual, pred), ...]}
    mae_labels: {"formula": "...", "model": "..."}"""
    left, top, plot_h, bottom = 118, 150, 240, 108
    plot_w = VIEW_W - left - 34
    h = top + plot_h + bottom
    all_vals = [v for pts in points.values() for pair in pts for v in pair]
    lo = min(all_vals) * 0.92
    hi = max(all_vals) * 1.06

    def px(v):
        return left + plot_w * (v - lo) / (hi - lo)

    def py(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 76, subtitle, 22, fill=SUB, anchor="middle")]
    # shared-scale gridlines; a ladder step keeps <= 6 labels per axis, so
    # neighbouring tick labels can never overprint
    step = _tick_step(hi - lo)
    tick = (int(lo // step) + 1) * step
    while tick <= hi:
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>'
                     % (left, py(tick), left + plot_w, py(tick), GRID))
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>'
                     % (px(tick), top, px(tick), top + plot_h, GRID))
        parts.append(_text(left - 12, py(tick) + 7, "{:,.0f}".format(tick), 22,
                           fill=SUB, anchor="end"))
        parts.append(_text(px(tick), top + plot_h + 32, "{:,.0f}".format(tick), 22,
                           fill=SUB, anchor="middle"))
        tick += step
    # the perfect-prediction diagonal
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5" stroke-dasharray="7 6"/>'
                 % (px(lo), py(lo), px(hi), py(hi), AXIS))
    for name, color in (("model", BLUE), ("formula", ORANGE)):
        for actual, pred in points[name]:
            parts.append('<circle cx="%.1f" cy="%.1f" r="6" fill="%s" opacity="0.75"/>'
                         % (px(actual), py(pred), color))
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (left, top, left, top + plot_h, AXIS))
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (left, top + plot_h, left + plot_w, top + plot_h, AXIS))
    # legend stacked on its own rows (width-aware, above the plot)
    for i, (name, color) in enumerate((("model", BLUE), ("formula", ORANGE))):
        _legend_row(parts, left + 16, top - 38 + i * 30,
                    [("%s (MAE %s)" % (name, mae_labels[name]), color, 1.0)])
    mid_x = left + plot_w / 2
    parts.append(_text(mid_x, top + plot_h + 62,
                       "actual anchor salary -> predicted (EUR 2026)",
                       22, fill=SUB, anchor="middle"))
    parts.append(_text(mid_x, top + plot_h + 88,
                       "on the dashed diagonal = a perfect prediction",
                       22, fill=SUB, anchor="middle"))
    _write(out_path, _svg("\n".join(parts), h))


def factor_pairs_svg(rows, out_path, title, subtitle):
    """rows: [{factor, model_eur, formula_eur}] - paired horizontal bars."""
    row_h = 46
    top = 150
    label_w, left, bar_w = 320, 60, 200
    cap_y = top + row_h * len(rows) + 40
    h = int(cap_y + 24)
    peak = max(1.0, max(abs(r["model_eur"]) for r in rows),
               max(abs(r["formula_eur"]) for r in rows)) * 1.15
    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 76, subtitle, 22, fill=SUB, anchor="middle")]
    _legend_row(parts, left, 90,
                [("model says", BLUE, 1.0),
                 ("comparator formula", ORANGE, 0.45)])
    zero_x = left + label_w + bar_w + 20
    span = VIEW_W - zero_x - 90
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (zero_x, top - 30, zero_x, cap_y - 48, AXIS))
    for i, r in enumerate(rows):
        y = top + row_h * i
        parts.append(_text(left, y + 16, r["factor"], 22, fill=INK))
        for key, color, dy in (("formula_eur", ORANGE, -9),
                               ("model_eur", BLUE, 9)):
            v = r[key]
            w = max(2.0, abs(v) / peak * span / 2)
            x = zero_x if v >= 0 else zero_x - w
            opacity = ' opacity="0.45"' if key == "formula_eur" else ""
            parts.append('<rect x="%.1f" y="%.1f" width="%.1f" height="16" rx="3" fill="%s"%s/>'
                         % (x, y + dy, w, color, opacity))
        mx = zero_x + (r["model_eur"] / peak * span / 2 if r["model_eur"] >= 0 else -2)
        parts.append(_text(mx + (10 if r["model_eur"] >= 0 else -10), y + 22,
                           _eur(r["model_eur"]), 22, fill=BLUE,
                           anchor="start" if r["model_eur"] >= 0 else "end"))
    parts.append(_text(VIEW_W / 2, cap_y,
                       "model contrast vs the comparator formula",
                       22, fill=SUB, anchor="middle"))
    _write(out_path, _svg("\n".join(parts), h))


def bucket_mae_svg(buckets, series, out_path, title, subtitle):
    """buckets: [label, ...]; series: {"formula": [mae...], "model": [mae...]}"""
    h, top = 480, 160
    group_w, bar_w, bar_h = 160, 52, 230
    x0 = 110
    peak = max(1.0, max(v for vals in series.values() for v in vals)) * 1.15
    y0 = top + bar_h
    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 76, subtitle, 22, fill=SUB, anchor="middle")]
    _legend_row(parts, x0, 90,
                [("formula (MAE)", ORANGE, 0.45), ("model (MAE)", BLUE, 1.0)])
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (x0 - 20, y0, x0 + len(buckets) * group_w, y0, AXIS))
    parts.append(_text(x0 - 14, y0 + 7, "0", 22, fill=SUB, anchor="end"))
    # top tick label kept inside the canvas (nothing hangs off the left edge)
    parts.append(_text(x0 - 14, top + 8, "{:,.0f}".format(peak / 1.15), 22,
                       fill=SUB, anchor="end"))
    for i, label in enumerate(buckets):
        gx = x0 + i * group_w
        for j, (name, color) in enumerate((("formula", ORANGE), ("model", BLUE))):
            v = series[name][i]
            bar_height = max(2.0, bar_h * v / peak)
            bx = gx + group_w / 2 - bar_w - 6 + j * (bar_w + 12)
            opacity = ' opacity="0.45"' if name == "formula" else ""
            parts.append('<rect x="%.1f" y="%.1f" width="%d" height="%.1f" fill="%s"%s/>'
                         % (bx, y0 - bar_height, bar_w, bar_height, color, opacity))
            # value labels on two staggered rows so side-by-side bars' labels
            # can never collide (56 px apart: real rendered glyph boxes are
            # ~31 px tall at font-size 22)
            label_y = y0 - bar_height - (10 if name == "formula" else 56)
            parts.append(_text(bx + bar_w / 2, label_y, "{:,.0f}".format(v), 22,
                               fill=INK if name == "model" else SUB,
                               anchor="middle",
                               weight="600" if name == "model" else "normal"))
        parts.append(_text(gx + group_w / 2, y0 + 34,
                           BUCKET_SHORT.get(label, label), 22, fill=SUB,
                           anchor="middle"))
    parts.append(_text(VIEW_W / 2, h - 16,
                       "formula vs model, by experience bucket",
                       22, fill=SUB, anchor="middle"))
    _write(out_path, _svg("\n".join(parts), h))


def _write(out_path, content):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)
