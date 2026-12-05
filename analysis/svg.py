"""Self-contained SVG figures for the benchmark (no plotting dependency).

Same style contract as the portfolio standard: every text element >= FONT_MIN
px in a 760-wide viewBox so the figures stay legible at GitHub phone width,
and the builders are pure functions of their inputs (byte-identical reruns).
"""
import os

VIEW_W = 760
FONT_MIN = 22
INK, SUB, GRID, AXIS = "#1d1d1f", "#6e6e73", "#e5e5ea", "#d2d2d7"
BLUE, ORANGE, GRAY, GREEN, RED = "#0a84ff", "#ff9f0a", "#8e8e93", "#30d158", "#ff453a"
FONT = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Helvetica Neue', Arial, sans-serif"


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


def scatter_svg(points, out_path, title, subtitle, mae_labels):
    """points: {"formula": [(actual, pred), ...], "model": [(actual, pred), ...]}
    mae_labels: {"formula": "...", "model": "..."}"""
    h, left, top, bottom = 440, 90, 104, 76
    plot_w, plot_h = VIEW_W - left - 30, h - top - bottom
    all_vals = [v for pts in points.values() for pair in pts for v in pair]
    lo = min(all_vals) * 0.92
    hi = max(all_vals) * 1.06

    def px(v):
        return left + plot_w * (v - lo) / (hi - lo)

    def py(v):
        return top + plot_h * (1 - (v - lo) / (hi - lo))

    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 74, subtitle, 22, fill=SUB, anchor="middle")]
    # gridlines every 50k EUR-ish
    step = 25000 if hi - lo > 150000 else 10000
    tick = (int(lo // step) + 1) * step
    while tick <= hi:
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>'
                     % (left, py(tick), left + plot_w, py(tick), GRID))
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>'
                     % (px(tick), top, px(tick), top + plot_h, GRID))
        parts.append(_text(left - 10, py(tick) + 7, "{:,.0f}".format(tick), 22, fill=SUB, anchor="end"))
        parts.append(_text(px(tick), top + plot_h + 32, "{:,.0f}".format(tick), 22, fill=SUB, anchor="middle"))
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
    lx = left + 16
    for name, color in (("model", BLUE), ("formula", ORANGE)):
        parts.append('<circle cx="%.1f" cy="%.1f" r="8" fill="%s"/>' % (lx + 8, top + 22, color))
        parts.append(_text(lx + 26, top + 30, "%s  (MAE %s)" % (name, mae_labels[name]), 22))
        lx += 300
    parts.append(_text(left + plot_w / 2, h - 18,
                       "actual anchor salary (EUR, 2026 terms)  ->  predicted (on the dashed line = perfect)",
                       22, fill=SUB, anchor="middle"))
    parts.append('<text x="%.1f" y="%.1f" font-size="22" fill="%s" text-anchor="middle" '
                 'font-family="%s" transform="rotate(-90 %.1f %.1f)">predicted EUR</text>'
                 % (left - 46, top + plot_h / 2, SUB, FONT, left - 46, top + plot_h / 2))
    _write(out_path, _svg("\n".join(parts), h))


def factor_pairs_svg(rows, out_path, title, subtitle):
    """rows: [{factor, model_eur, formula_eur}] - paired horizontal bars."""
    h = 150 + 46 * len(rows)
    label_w, left, bar_w, gap = 320, 60, 200, 6
    peak = max(1.0, max(abs(r["model_eur"]) for r in rows),
               max(abs(r["formula_eur"]) for r in rows)) * 1.15
    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 74, subtitle, 22, fill=SUB, anchor="middle")]
    parts.append('<rect x="%.1f" y="%.1f" width="18" height="18" rx="4" fill="%s"/>' % (label_w, 92, BLUE))
    parts.append(_text(label_w + 26, 107, "model says", 22))
    parts.append('<rect x="%.1f" y="%.1f" width="18" height="18" rx="4" fill="%s" opacity="0.45"/>' % (label_w + 170, 92, ORANGE))
    parts.append(_text(label_w + 196, 107, "report formula implies", 22))
    zero_x = left + label_w + bar_w + 20
    span = VIEW_W - zero_x - 90
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (zero_x, 120, zero_x, h - 40, AXIS))
    for i, r in enumerate(rows):
        y = 150 + 46 * i
        parts.append(_text(left, y + 16, r["factor"], 22, fill=INK))
        for j, (key, color, dy) in enumerate((("formula_eur", ORANGE, -9),
                                              ("model_eur", BLUE, 9))):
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
    parts.append(_text(VIEW_W / 2, h - 12, "EUR effect on the base profile's salary (model prediction contrast)",
                       22, fill=SUB, anchor="middle"))
    _write(out_path, _svg("\n".join(parts), h))


def bucket_mae_svg(buckets, series, out_path, title, subtitle):
    """buckets: [label, ...]; series: {"formula": [mae...], "model": [mae...]}"""
    h, top = 420, 120
    group_w, bar_w, bar_h = 170, 52, 220
    x0 = (VIEW_W - len(buckets) * group_w) / 2 + 6
    peak = max(1.0, max(v for vals in series.values() for v in vals)) * 1.15
    y0 = top + bar_h
    parts = [_text(VIEW_W / 2, 44, title, 30, anchor="middle", weight="600"),
             _text(VIEW_W / 2, 74, subtitle, 22, fill=SUB, anchor="middle")]
    lx = x0
    for name, color in (("formula", ORANGE), ("model", BLUE)):
        parts.append('<rect x="%.1f" y="%.1f" width="18" height="18" rx="4" fill="%s"%s/>'
                     % (lx, 88, color, ' opacity="0.45"' if name == "formula" else ""))
        parts.append(_text(lx + 26, 103, "%s (MAE)" % name, 22))
        lx += 220
    parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.5"/>'
                 % (x0 - 20, y0, x0 + len(buckets) * group_w, y0, AXIS))
    parts.append(_text(x0 - 28, y0 + 7, "0", 22, fill=SUB, anchor="end"))
    parts.append(_text(x0 - 28, top + 8, "{:,.0f}".format(peak / 1.15), 22, fill=SUB, anchor="end"))
    for i, label in enumerate(buckets):
        gx = x0 + i * group_w
        for j, (name, color) in enumerate((("formula", ORANGE), ("model", BLUE))):
            v = series[name][i]
            bar_height = max(2.0, bar_h * v / peak)
            bx = gx + group_w / 2 - bar_w - 6 + j * (bar_w + 12)
            opacity = ' opacity="0.45"' if name == "formula" else ""
            parts.append('<rect x="%.1f" y="%.1f" width="%d" height="%.1f" fill="%s"%s/>'
                         % (bx, y0 - bar_height, bar_w, bar_height, color, opacity))
            parts.append(_text(bx + bar_w / 2, y0 - bar_height - 8,
                               "{:,.0f}".format(v), 22, fill=INK if name == "model" else SUB,
                               anchor="middle", weight="600" if name == "model" else "normal"))
        parts.append(_text(gx + group_w / 2, y0 + 34, label, 22, fill=SUB, anchor="middle"))
    parts.append(_text(VIEW_W / 2, h - 14,
                       "mean absolute leave-one-out error on the real anchors, by experience bucket (EUR)",
                       22, fill=SUB, anchor="middle"))
    _write(out_path, _svg("\n".join(parts), h))


def _write(out_path, content):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(content)
