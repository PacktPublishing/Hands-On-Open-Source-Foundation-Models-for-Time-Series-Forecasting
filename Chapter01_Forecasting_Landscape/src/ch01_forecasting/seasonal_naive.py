"""Seasonal-naive reference row for Table 1.3: repeat the last 24 observed hours.

Run: python scripts/seasonal_naive.py
No model is trained or downloaded. Without --output-dir the command is
read-only: it scores the rule on the bundled ETTh1 data and prints the row.

The period of 24 hours is the daily cycle that AutoARIMA also uses, fixed
before scoring. The rule gives one forecast path and no spread, so its
empirical CRPS equals its MAE and it has no prediction intervals.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .artifacts import fresh_output_dir, utc_now
from .metrics import score_forecast
from .run_zoo import ROOT, ORIGINS, HORIZON, DATA_SHA256, load_data

NAME = 'Seasonal-Naive-24'
SEASON = 24
# Values printed in Table 1.3 (MAE and CRPS in degrees Celsius).
BOOK_ROW = {'MAE': 2.287, 'sMAPE_percent': 23.11, 'CRPS': 2.287}


def seasonal_naive(history, horizon=HORIZON, season=SEASON):
    """Repeat the last `season` observations until `horizon` steps are filled."""
    history = np.asarray(history, dtype=float)
    if len(history) < season:
        raise ValueError('History is shorter than one season')
    return np.resize(history[-season:], horizon)


def score_origins(frame):
    """Score the rule at the chapter's three fixed origins.

    Only observations before each origin are used. Interval columns are left
    out: a single path has no spread, so coverage and width are not defined.
    """
    rows = []
    for origin in ORIGINS:
        point = seasonal_naive(frame.y.iloc[:origin].to_numpy())
        actual = frame.y.iloc[origin:origin + HORIZON].to_numpy()
        scores = score_forecast(actual, point[None, :], point)
        rows.append({'model': NAME, 'origin_index': origin,
                     **{key: scores[key] for key in ('MAE', 'sMAPE_percent', 'CRPS')}})
    return pd.DataFrame(rows)


def check_book_row(metrics):
    """Confirm the mean scores round to the values printed in Table 1.3."""
    row = metrics.iloc[0]
    if round(row.MAE, 3) != BOOK_ROW['MAE'] or round(row.CRPS, 3) != BOOK_ROW['CRPS'] \
            or round(row.sMAPE_percent, 2) != BOOK_ROW['sMAPE_percent']:
        raise AssertionError(f'Seasonal-naive scores differ from Table 1.3: {row.to_dict()}')
    np.testing.assert_allclose(row.CRPS, row.MAE, rtol=1e-12)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='Also save the scores to a new or empty folder (default: print only)')
    args = parser.parse_args(argv)
    per_origin = score_origins(load_data(download=False))
    metrics = per_origin.drop(columns='origin_index').groupby('model', sort=False).mean().reset_index()
    check_book_row(metrics)
    print(per_origin.to_string(index=False))
    print(metrics.to_string(index=False))
    row = metrics.iloc[0]
    print(f'Table 1.3 row: Seasonal naive (24 h) & {row.MAE:.3f} & {row.sMAPE_percent:.2f} '
          f'& {row.CRPS:.3f} & & ')
    if args.output_dir is None:
        return None
    try:
        output = fresh_output_dir(args.output_dir, root=ROOT, prefix='seasonal_naive')
    except ValueError as exc:
        parser.error(str(exc))
    per_origin.to_csv(output / 'seasonal_naive_scores_by_origin.csv', index=False)
    metrics.to_csv(output / 'seasonal_naive_metrics.csv', index=False)
    record = {'created_utc': utc_now(), 'rule': f'repeat the last {SEASON} observed hours',
              'season': SEASON, 'horizon': HORIZON, 'origins': list(ORIGINS),
              'data_sha256': DATA_SHA256, 'models_run': 'none',
              'crps': 'single path, so CRPS equals MAE; no intervals'}
    (output / 'seasonal_naive_manifest.json').write_text(json.dumps(record, indent=2) + '\n',
                                                         encoding='utf-8')
    print(f'Saved to {output}')
    return output


if __name__ == '__main__':
    main()
