import pytest

from supervised.utils.report_html import style_report_content


@pytest.mark.parametrize("stacked", ["False", "True"])
def test_styled_leaderboard_preserves_scores_links_and_optional_columns(stacked):
    html = f'''<h1>AutoML Leaderboard</h1>
<table><thead><tr><th>Best model</th><th>name</th><th>model_type</th>
<th>is_stacked</th><th>metric_type</th><th>metric_value</th><th>train_time</th>
<th>fairness_group</th></tr></thead><tbody>
<tr><td></td><td><a onclick="toggleShow('candidate')">candidate</a></td><td>LightGBM</td>
<td>{stacked}</td><td>auc</td><td>0.95</td><td>12</td><td>0.7</td></tr>
<tr><td><strong>the best</strong></td><td><a onclick="toggleShow('ensemble')">Ensemble</a></td>
<td>Ensemble</td><td>False</td><td>auc</td><td>0.94</td><td>1</td><td>0.9</td></tr>
</tbody></table><blockquote>Notice below table</blockquote>'''
    result = style_report_content(html, main=True)
    assert 'onclick="toggleShow(\'candidate\')"' in result
    assert 'onclick="toggleShow(\'ensemble\')"' in result
    assert 'mljar-stat-v">Ensemble</span>' in result
    assert 'mljar-stat-v">0.94</span>' in result
    assert 'mljar-stat-v">2</span>' in result
    assert 'mljar-best-badge">Best</span>' in result
    assert '>0.95</td>' in result and '>0.94</td>' in result
    assert '>0.7</td>' in result and '>0.9</td>' in result
    assert '>fairness_group</th>' in result
    assert '>AUC</th>' in result and '>Train time (s)</th>' in result
    assert ('>Stacked</th>' in result) == (stacked == "True")
    assert result.index('</table>') < result.index('Notice below table')


def test_model_cards_escape_values_and_keep_back_navigation():
    html = '''<h1>Summary of candidate</h1>
<p><a onclick="toggleShow('main')">&lt;&lt; Go back</a></p>
<ul><li><strong>nested_cv</strong>: {'outer_folds': 8, 'label': '&lt;script&gt;'}</li>
<li><strong>alpha</strong>: 0.1</li></ul>
<ul><li>Ordinary prose</li></ul>
<table><thead><tr><th>Metric</th><th>Score</th></tr></thead>
<tbody><tr><td>auc</td><td>nan</td></tr></tbody></table>'''
    result = style_report_content(html)
    assert result.index('Back to leaderboard') < result.index('<h1>candidate</h1>')
    assert 'onclick="toggleShow(\'main\')"' in result
    assert 'mljar-param--wide' in result and 'mljar-subparam' in result
    assert '&lt;script&gt;' in result and '<script>' not in result
    assert '>0.1</span>' in result
    assert '<ul><li>Ordinary prose</li></ul>' in result
    assert 'mljar-na">&mdash;</span>' in result


@pytest.mark.parametrize("evaluated", [1, 8])
def test_nested_validation_explains_actual_splits_and_preserves_audit(evaluated):
    html = f'''<h1>Summary of candidate</h1>
<p><a onclick="toggleShow('main')">&lt;&lt; Go back</a></p>
<h2>LightGBM</h2><ul><li><strong>learning_rate</strong>: 0.05</li></ul>
<h2>Validation</h2><ul><li><strong>nested_cv</strong>: {{'version': 'rc21_sampled_inner_v1',
'outer_folds': 5, 'inner_folds': 8, 'requested_outer_folds': 8, 'requested_inner_folds': 8,
'training_rows': 455, 'evaluated_inner_folds': {evaluated}, 'inner_sampling_seed': 1906}}</li>
<li><strong>shuffle</strong>: True</li><li><strong>stratify</strong>: False</li></ul>
<h2>Optimized metric</h2><p>auc</p>
<p>Mean outer-fold auc: <strong>0.992557</strong>.</p>
<p><a href="candidate/nested-validation.json">Split and refit audit</a>.</p>
<h2>Training time</h2><p>23.4 seconds</p>'''
    result = style_report_content(html)
    assert '5-fold nested CV' in result
    assert f'evaluate {evaluated} of 8 inner splits' in result
    assert '455 training rows' in result
    assert 'rc21_sampled_inner_v1' not in result and 'requested_' not in result
    assert '<dt>Preserve class proportions</dt><dd>No</dd>' in result
    assert '<summary>Validation details</summary>' in result
    assert 'href="candidate/nested-validation.json"' in result
    assert result.index('<summary>Validation details</summary>') < result.index('Download validation audit (JSON)') < result.index('</details>')
    assert 'download>Download validation audit (JSON)' in result
    assert 'Split and refit audit</a>' not in result
    assert 'mljar-stat-v">0.992557</span>' in result
    assert 'mljar-stat-v">23.4 s</span>' in result
    assert '<h2>Hyperparameters</h2>' in result
    assert result.index('Back to leaderboard') < result.index('mljar-model-type') < result.index('<h1>candidate</h1>')
