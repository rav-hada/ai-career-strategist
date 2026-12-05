"""Figures: deterministic, self-contained, legible at phone width, and
bounds-safe - every text fits the canvas and nothing overprints another
text's row (the regression guard for the clipping and overprinting an
independent render check found at commit 8149aa6)."""
import xml.etree.ElementTree as ET

import svg

POINTS = {
    "formula": [(70000, 65000), (90000, 95000), (130000, 145000),
                (25000, 40000), (80000, 77000)],
    "model": [(70000, 68000), (90000, 92000), (130000, 160000),
              (25000, 35000), (80000, 81000)],
}
CONTRASTS = [
    # no location row: a city-vs-national model contrast is not
    # identifiable from real data (see analysis/core.py)
    {"factor": "Experience: 11-25 vs 3-5 years", "model_eur": 48018.0,
     "formula_eur": 17229.0},
    {"factor": "No degree vs degree", "model_eur": -10596.0,
     "formula_eur": -9250.0},
    {"factor": "Company 1-50 vs 51-500", "model_eur": -12630.0,
     "formula_eur": -6947.0},
]
BUCKETS = ["1 - 2 Jahre", "3 - 5 Jahre", "6 - 10 Jahre", "11 - 25 Jahre"]


def _build_all(out_dir):
    svg.scatter_svg(POINTS, str(out_dir / "scatter.svg"),
                    "Real vs predicted salaries",
                    "the 27 real anchors (leave-one-out)",
                    {"formula": "EUR 19,932", "model": "EUR 15,427"})
    svg.factor_pairs_svg(CONTRASTS, str(out_dir / "factors.svg"),
                         "What each factor is worth (EUR)",
                         "prediction contrast on the fixed base profile")
    svg.bucket_mae_svg(BUCKETS,
                       {"formula": [14562, 15805, 6095, 48344],
                        "model": [13307, 16333, 10408, 22230]},
                       str(out_dir / "buckets.svg"),
                       "Where the errors live, by experience",
                       "mean absolute leave-one-out error (EUR)")


def _texts(content):
    root = ET.fromstring(content)
    ns = "{http://www.w3.org/2000/svg}"
    return root.findall(".//" + ns + "text")


def _extents(content):
    """(left, right, baseline_y, row_tolerance, text) per text element."""
    items = []
    for text in _texts(content):
        size = float(text.get("font-size"))
        content_str = "".join(text.itertext())
        est = 0.62 * size * len(content_str)
        x = float(text.get("x"))
        y = float(text.get("y"))
        anchor = text.get("text-anchor", "start")
        left = x - est if anchor == "end" else (x - est / 2 if anchor == "middle" else x)
        items.append((left, left + est, y, 0.75 * size, content_str))
    return items


def test_figures_deterministic(tmp_path):
    _build_all(tmp_path)
    first = {p.name: p.read_text() for p in sorted(tmp_path.glob("*.svg"))}
    for p in tmp_path.glob("*.svg"):
        p.unlink()
    _build_all(tmp_path)
    second = {p.name: p.read_text() for p in sorted(tmp_path.glob("*.svg"))}
    assert first == second


def test_all_text_legible_at_phone_width(tmp_path):
    _build_all(tmp_path)
    for path in sorted(tmp_path.glob("*.svg")):
        root = ET.fromstring(path.read_text())
        assert root.get("viewBox").startswith("0 0 760 ")
        for text in _texts(path.read_text()):
            size = int(text.get("font-size"))
            assert size * 390 / 760.0 >= 11.0, path.name


def test_all_text_fits_inside_the_canvas(tmp_path):
    """Estimated extent (0.62 x font-size x characters, anchor-aware) must
    stay inside the canvas: long strings are shortened or split by the
    builders, never clipped."""
    _build_all(tmp_path)
    for path in sorted(tmp_path.glob("*.svg")):
        root = ET.fromstring(path.read_text())
        height = float(root.get("height"))
        for left, right, y, tol, content in _extents(path.read_text()):
            assert left >= -0.5 and right <= 760.5, (path.name, content)
            assert y - tol >= -0.5 and y <= height + 0.5, (path.name, content)


def test_no_text_overprints_other_text(tmp_path):
    """Two texts whose rows overlap must not overlap horizontally either -
    the guard for caption-over-row and label-collision clipping."""
    _build_all(tmp_path)
    for path in sorted(tmp_path.glob("*.svg")):
        items = _extents(path.read_text())
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                l1, r1, y1, t1, c1 = items[i]
                l2, r2, y2, t2, c2 = items[j]
                same_row = abs(y1 - y2) < max(t1, t2)
                overlap = min(r1, r2) - max(l1, l2)
                assert not (same_row and overlap > 1.0), (path.name, c1, c2)


def test_no_bad_numbers_or_external_refs(tmp_path):
    _build_all(tmp_path)
    for path in sorted(tmp_path.glob("*.svg")):
        content = path.read_text()
        assert "href" not in content
        for text in _texts(content):
            joined = "".join(text.itertext())
            assert "nan" not in joined.lower()
            assert "inf" not in joined.lower()


def test_scatter_mentions_both_maes(tmp_path):
    svg.scatter_svg(POINTS, str(tmp_path / "scatter.svg"),
                    "Real vs predicted salaries", "s",
                    {"formula": "EUR 19,932", "model": "EUR 15,427"})
    content = (tmp_path / "scatter.svg").read_text()
    assert "EUR 19,932" in content and "EUR 15,427" in content
