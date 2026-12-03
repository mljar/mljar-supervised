"""Verify a local Mercury app and capture its real UI; never train or publish.

Requires playwright and a local Google Chrome executable. First run
 audit_prediction_app.py to prepare reference predictions and sample-input.csv.
Start Mercury separately, then pass its localhost URL and the audited run folder.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from playwright.sync_api import sync_playwright, expect


def capture(url, run):
    parsed = urlsplit(url)
    if parsed.hostname not in ('127.0.0.1', 'localhost') or parsed.scheme != 'http':
        raise ValueError('This capture recipe is for a local HTTP server.')
    record = json.loads((run / 'audit.json').read_text())
    expected_single = pd.read_csv(run / 'default-form-prediction.csv')
    classification = record['task'] != 'regression'
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=shutil.which('google-chrome'), headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 710}, accept_downloads=True)
            page.goto(url.rstrip('/') + '/mercury/predict_single', wait_until='domcontentloaded')
            page.get_by_text(re.compile('Predicted label|Predicted value', re.I)).wait_for(timeout=60000)
            if classification:
                row = page.locator('table tbody tr').first
                row.wait_for(timeout=60000)
                np.testing.assert_allclose(
                    [float(x) for x in row.locator('td').all_text_contents()],
                    expected_single.iloc[0].to_numpy(dtype=float), rtol=1e-10, atol=1e-10,
                )
            else:
                page.get_by_text(f'{expected_single.prediction.iloc[0]:.6g}', exact=True).wait_for(timeout=60000)
            # Three context plots plus one importance plot in these two exports.
            page.locator('img').nth(3).wait_for(timeout=60000)
            page.screenshot(path=str(run / 'single.png'))
            page.get_by_role('button', name='Open navigation menu').click()
            page.locator('a[href="/mercury/predict_batch"]').click()
            page.locator('input[type="file"]').wait_for(state='attached', timeout=60000)
            page.locator('input[type="file"]').set_input_files(str(run / 'sample-input.csv'))
            page.locator('table tbody tr').nth(4).wait_for(timeout=60000)
            with page.expect_download() as downloaded:
                page.get_by_role('button', name='Download predictions', exact=True).click()
            downloaded.value.save_as(run / 'browser-predictions.csv')
            actual = pd.read_csv(run / 'browser-predictions.csv')
            sample = pd.read_csv(run / 'sample-input.csv')
            original = pd.read_csv(run / 'inputs.csv')
            indices = original.dropna().head(5).index
            expected = pd.read_csv(run / 'app-predictions.csv').drop(columns=['example_row']).loc[indices].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual[sample.columns], sample, check_dtype=False)
            pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, atol=1e-10, rtol=1e-10)
            expect(page.get_by_role('button', name='Download predictions', exact=True)).to_be_enabled(timeout=60000)
            page.locator('img').first.wait_for(timeout=60000)
            page.set_viewport_size({'width': 1280, 'height': 675})
            # Scroll the actual table to its output columns; do not alter its data or CSS.
            page.locator('table').evaluate('''table => {
                let parent = table.parentElement;
                while (parent && parent.scrollWidth <= parent.clientWidth) parent = parent.parentElement;
                if (parent) parent.scrollLeft = parent.scrollWidth;
                for (let el = table.parentElement; el; el = el.parentElement) el.scrollTop = 0;
                window.scrollTo(0, 0);
            }''')
            page.evaluate('() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))')
            page.mouse.move(1100, 100)
            page.screenshot(path=str(run / 'batch.png'))
            evidence = {'browser': browser.version, 'url': url, 'single_prediction_verified': True,
                        'uploaded_rows': len(sample), 'actual_download_matches_original': True,
                        'capture_width': 1280, 'single_height': 710, 'batch_height': 675,
                        'batch_table_scrolled_to_output_columns': True}
            (run / 'browser-check.json').write_text(json.dumps(evidence, indent=2) + '\n')
            print(json.dumps(evidence, indent=2))
        finally:
            browser.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('url')
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    capture(args.url, args.run.resolve())
