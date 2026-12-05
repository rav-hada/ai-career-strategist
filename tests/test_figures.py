"""Figures: deterministic, self-contained, legible at phone width."""
import xml.etree.ElementTree as ET

import svg

POINTS = {
    "formula": [(70000, 65000), (90000, 95000), (130000, 145000),
                (25000, 40000), (80000, 77000)],
    "model": [(70000, 68000), (90000, 92000), (130000, 160000),
              (25000, 35000), (80000, 81000)],
}
CONTRASTS = [
    {"factor": "Location: München vs national", "model_eur": 12935.0,
     "formula_eur": 14468.0},
    {"factor": "Experience: 11-25 vs 3-5 years", "model_eur": 48018.0,
     "formula_eur": 17229.0},
    {"factor": "No degree vs degree", "model_eur": -10596.0,
     "formula_eur": -9250.0},
]
BUCKETS = ["1 - 2 Jahre", "3 - 5 Jahre", "6 - 10 Jahre", "11 - 25 Jahre"]


def _build_all(out_dir):
    svg.scatter_svg(POINTS, str(out_dir / "scatter.svg"), "title", "subtitle",
                    {"formula": "EUR 19,932", "model": "EUR 15,427"})
    svg.factor_pairs_svg(CONTRASTS, str(out_dir / "factors.svg"), "t", "s")
    svg.bucket_mae_svg(BUCKETS,
                       {"formula": [14562, 15805, 6095, 48344],
                        "model": [13307, 16333, 10408, 22230]},
                       str(out_dir / "buckets.svg"), "t", "s")


def _texts(content):
    root = ET.fromstring(content)
    ns = "{http://www.w3.org/2000/svg}"
    return root.findall(".//" + ns + "text")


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
    svg.scatter_svg(POINTS, str(tmp_path / "scatter.svg"), "t", "s",
                    {"formula": "EUR 19,932", "model": "EUR 15,427"})
    content = (tmp_path / "scatter.svg").read_text()
    assert "EUR 19,932" in content and "EUR 15,427" in content
