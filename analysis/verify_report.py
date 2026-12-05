"""Fails (exit 1) if the committed benchmark report, the results JSON or the
README numbers no longer match a fresh run of analysis/run_analysis.py.

    python analysis/verify_report.py
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(REPO, "reports")
README = os.path.join(REPO, "README.md")
ANALYSIS = os.path.join(REPO, "analysis", "run_analysis.py")


def main():
    committed = sorted(glob.glob(os.path.join(REPORTS, "salary_benchmark_*.md")))
    if not committed:
        sys.exit("FAIL: no committed report found under reports/")
    report_path = committed[-1]
    date = re.search(r"salary_benchmark_(\d{4}-\d{2}-\d{2})\.md$", report_path).group(1)

    tmp = tempfile.mkdtemp(prefix="acs-verify-")
    subprocess.run([sys.executable, ANALYSIS, "--date", date,
                    "--reports-dir", tmp,
                    "--figures-dir", os.path.join(tmp, "figures")],
                   check=True, capture_output=True)

    with open(report_path, encoding="utf-8") as fh:
        old_report = fh.read()
    with open(os.path.join(tmp, "salary_benchmark_%s.md" % date), encoding="utf-8") as fh:
        new_report = fh.read()
    if old_report != new_report:
        sys.exit("FAIL: committed report differs from a fresh run (rerun "
                 "analysis/run_analysis.py --date %s and diff)" % date)

    with open(os.path.join(REPORTS, "salary_benchmark_results.json"), encoding="utf-8") as fh:
        old_json = json.load(fh)
    with open(os.path.join(tmp, "salary_benchmark_results.json"), encoding="utf-8") as fh:
        new_json = json.load(fh)
    old_json.pop("environment", None)
    new_json.pop("environment", None)
    if old_json != new_json:
        sys.exit("FAIL: committed salary_benchmark_results.json differs from a "
                 "fresh run (environment versions are ignored)")

    with open(README, encoding="utf-8") as fh:
        readme = fh.read()

    # The claims the README makes, in the exact formats it writes them.
    checks = ["{:,}".format(old_json["n_anchors"]),
              "{:,}".format(old_json["n_synthetic"]),
              "{:,.0f}".format(old_json["anchors_median_2026"])]
    for variant in ("floor", "formula", "formula_no_override",
                    "model_additive", "model_interaction"):
        m = old_json["metrics"][variant]
        checks += ["{:,.0f}".format(m["mae"]), "{:,.0f}".format(m["median_ae"])]
    p = old_json["paired"]["model_vs_formula"]
    checks += ["{:+,.0f}".format(p["mean_diff"]), "{:,.0f}".format(p["se"]),
               "%d wins" % p["wins"], "%d losses" % p["losses"]]
    for key in ("model_additive_vs_formula", "formula_override_vs_raw"):
        p = old_json["paired"][key]
        checks += ["{:+,.0f}".format(p["mean_diff"]), "{:,.0f}".format(p["se"])]
    bm = old_json["bucket_mae"]
    for i in range(len(bm["buckets"])):
        checks += ["{:,.0f}".format(bm["formula"][i]),
                   "{:,.0f}".format(bm["model_interaction"][i]),
                   "%d" % old_json["bucket_counts"][i]]
    for c in old_json["contrasts"]:
        checks += ["{:+,.0f}".format(c["model_eur"]),
                   "{:+,.0f}".format(c["formula_eur"])]
    for s in old_json["scenarios"]:
        checks += ["{:,.0f}".format(s["formula_eur"]), "{:,.0f}".format(s["model_eur"])]

    missing = [c for c in checks if c not in readme]
    if missing:
        sys.exit("FAIL: README no longer matches the benchmark (missing: %s). "
                 "Regenerate and update README.md from "
                 "reports/salary_benchmark_results.json."
                 % ", ".join(missing[:10]))

    print("PASS: report and JSON byte-identical on rerun; all %d README numbers match"
          % len(checks))


if __name__ == "__main__":
    main()
