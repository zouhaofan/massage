"""Check exported aggregates and input provenance without retraining."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

from run_extrema_supplement import MEANS, COUNTS


def run(source, out):
    hashes = json.loads((out / "qa/source_hashes.json").read_text(encoding="utf-8"))
    for name, sha in hashes.items():
        for path in (source / name, out / "data" / Path(name).name):
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
    scores = pd.read_csv(out / "metrics_all_tolerances.csv")
    summary = pd.read_csv(out / "summary_all_tolerances.csv")
    assert len(scores) == 108 and len(summary) == 36
    for row in summary.itertuples(index=False):
        block = scores[(scores.evaluation_axis == row.evaluation_axis) &
                       (scores.group == row.group) & (scores.tolerance_pct == row.tolerance_pct)]
        assert len(block) == 3 and row.n_records == 3
        for key in MEANS:
            values = block[key].to_numpy()
            valid = values[np.isfinite(values)]
            assert getattr(row, key+"_valid_records") == len(valid)
            expected = np.mean(valid) if len(valid) else np.nan
            std = np.std(valid, ddof=1) if len(valid) > 1 else np.nan
            np.testing.assert_allclose(getattr(row, key+"_mean"), expected, atol=1e-12)
            np.testing.assert_allclose(getattr(row, key+"_std"), std, atol=1e-12)
        for key in COUNTS:
            assert getattr(row, key+"_total") == int(block[key].sum())
    pd.testing.assert_frame_equal(pd.read_csv(out / "summary_primary.csv"),
                                  summary[summary.tolerance_pct == 5].reset_index(drop=True))
    expected_main = summary[(summary.evaluation_axis == "registered_shape") & (summary.tolerance_pct == 5)]
    translated = pd.read_csv(out / "extrema_results_zh.csv")
    assert len(translated) == 6
    for row, text in zip(expected_main.itertuples(index=False), translated.itertuples(index=False, name=None)):
        assert f"{row.extrema_mae_N_mean:.3f}" in text[2]
        assert f"{row.f1_mean*100:.1f}" in text[3]
        assert text[5] == f"{row.matched_events_total} / {row.true_events_total}"

    class Links(HTMLParser):
        local = []

        def handle_starttag(self, tag, attrs):
            for name, value in attrs:
                if name in ("href", "src") and value and not urlsplit(value).scheme:
                    self.local.append(unquote(urlsplit(value).path))

    parser = Links()
    parser.feed((out / "RESULTS.html").read_text(encoding="utf-8"))
    # A newly reproduced report may use this README from the archive.
    for link in parser.local:
        if link == "reproduce/README.md" and not (out / link).exists():
            continue
        assert (out / link).is_file(), link
    result = {"status": "PASS", "input_hashes_unchanged": len(hashes),
              "aggregate_rows_recomputed": len(summary), "numeric_rows_read_back": len(scores),
              "primary_chinese_table_checked": True, "local_report_links_checked": len(parser.local)}
    (out / "qa/delivery_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.output.resolve())
