"""Presentation helpers for generated AutoML reports."""

import ast
import re
from html import escape, unescape


def _text(markup):
    return unescape(re.sub(r"<[^>]+>", "", markup)).strip()


def _metric_label(name):
    return {"auc": "AUC", "rmse": "RMSE", "mse": "MSE", "mae": "MAE",
            "r2": "R²", "logloss": "Log loss"}.get(name, name)


def _format_table(table, leaderboard=False):
    header = re.search(r"<thead>(.*?)</thead>", table, re.S)
    body = re.search(r"<tbody>(.*?)</tbody>", table, re.S)
    if not header or not body:
        return f'<div class="mljar-table-wrap">{table}</div>', ""
    headings = re.findall(r"<th\b[^>]*>(.*?)</th>", header[1], re.S)
    rows = [re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.S)
            for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", body[1], re.S)]
    keys = [_text(cell) for cell in headings]
    if any(len(row) != len(headings) for row in rows):
        return f'<div class="mljar-table-wrap">{table}</div>', ""
    is_leaderboard = leaderboard and {"name", "metric_type", "metric_value"}.issubset(keys)
    columns = list(range(len(keys)))
    labels = keys[:]
    summary = ""
    best_index = keys.index("Best model") if "Best model" in keys else None
    best_row = None
    if is_leaderboard:
        metric_index = keys.index("metric_type")
        metrics = {_text(row[metric_index]) for row in rows}
        hidden = {"Best model", "selected_boosting_rounds", "mean_fold_metric_value"}
        if "fairness_metric" in keys:
            fairness_index = keys.index("fairness_metric")
            fairness_metrics = {_text(row[fairness_index]) for row in rows}
            if len(fairness_metrics) == 1:
                fairness_metric = next(iter(fairness_metrics))
                for i, key in enumerate(keys):
                    if key.startswith("fairness_") and key != "fairness_metric":
                        labels[i] = fairness_metric + "_" + key[len("fairness_"):]
                hidden.add("fairness_metric")
        columns = [i for i in columns if keys[i] not in hidden]
        if len(metrics) == 1:
            columns.remove(metric_index)
            labels[keys.index("metric_value")] = _metric_label(next(iter(metrics)))
        if "is_stacked" in keys:
            index = keys.index("is_stacked")
            if all(_text(row[index]).lower() == "false" for row in rows):
                columns.remove(index)
        names = {"name": "Name", "model_type": "Model type", "train_time": "Train time (s)",
                 "is_stacked": "Stacked", "metric_type": "Metric", "metric_value": "Score"}
        labels = [names.get(label, label) for label in labels]
        if best_index is not None:
            best_row = next((row for row in rows if _text(row[best_index]) == "the best"), None)
        if best_row is not None:
            stats = [("Best model", _text(best_row[keys.index("name")])),
                     (_metric_label(_text(best_row[metric_index])), _text(best_row[keys.index("metric_value")])),
                     ("Models", str(len(rows)))]
            summary = '<div class="mljar-summary">' + "".join(
                '<div class="mljar-stat"><span class="mljar-stat-k">'
                + escape(label) + '</span><span class="mljar-stat-v">'
                + escape(value) + '</span></div>' for label, value in stats
            ) + '</div>'

    def numeric(index):
        values = [_text(row[index]) for row in rows if _text(row[index]).lower() not in {"", "nan", "none"}]
        try:
            return bool(values) and all(float(value) == float(value) for value in values)
        except ValueError:
            return False

    align = {index: "right" if numeric(index) else "left" for index in columns}
    wrapper = "mljar-table-wrap mljar-leaderboard" if is_leaderboard else "mljar-table-wrap"
    result = [f'<div class="{wrapper}"><table class="styled-table"><thead><tr>']
    result.extend(f'<th style="text-align: {align[i]};">{escape(labels[i])}</th>' for i in columns)
    result.append('</tr></thead><tbody>')
    for row in rows:
        best = row is best_row
        clickable = is_leaderboard and re.search(r"<a\b", row[keys.index("name")])
        classes = (["mljar-model-row"] if clickable else []) + (["mljar-best-row"] if best else [])
        attributes = f' class="{" ".join(classes)}"' if classes else ""
        if clickable:
            name = escape(_text(row[keys.index("name")]), quote=True)
            attributes += (
                f' tabindex="0" role="link" aria-label="Open report for {name}"'
                ' onclick="if (!event.target.closest(\'a, button, input, select, textarea\')) '
                'this.querySelector(\'a.mljar-model-name\').click();"'
                ' onkeydown="if (event.target === this && (event.key === \'Enter\' || event.key === \' \')) '
                '{ event.preventDefault(); this.querySelector(\'a.mljar-model-name\').click(); }"'
            )
        result.append(f'<tr{attributes}>')
        for i in columns:
            value = row[i]
            if _text(value).lower() in {"nan", "none"}:
                value = '<span class="mljar-na">&mdash;</span>'
            if clickable and keys[i] == "name":
                value = re.sub(r"<a\b", '<a class="mljar-model-name"', value, count=1)
            if best and keys[i] == "name":
                value += '<span class="mljar-best-badge">Best</span>'
            result.append(f'<td style="text-align: {align[i]};">{value}</td>')
        result.append('</tr>')
    result.append('</tbody></table></div>')
    return "".join(result), summary


def _format_params(match):
    items = re.findall(r"<li>(.*?)</li>", match[1], re.S)
    parsed = [re.fullmatch(r"\s*<strong>(.*?)</strong>:\s*(.*?)\s*", item, re.S) for item in items]
    if not items or not all(parsed):
        return match[0]
    cards = []
    for item in parsed:
        key, value = _text(item[1]), _text(item[2])
        nested = None
        if value.startswith("{") and len(value) < 10000:
            try:
                nested = ast.literal_eval(value)
            except (ValueError, SyntaxError, RecursionError):
                pass
        wide = isinstance(nested, dict)
        if wide:
            rendered = '<span class="mljar-param-v mljar-param-dict">' + "".join(
                '<span class="mljar-subparam"><span class="mljar-param-k">'
                + escape(str(k)) + '</span> ' + escape(str(v)) + '</span>'
                for k, v in nested.items()
            ) + '</span>'
        else:
            rendered = '<span class="mljar-param-v">' + escape(value) + '</span>'
        cards.append('<div class="mljar-param' + (' mljar-param--wide' if wide else '')
                     + '"><span class="mljar-param-k">' + escape(key) + '</span>' + rendered + '</div>')
    return '<div class="mljar-params">' + "".join(cards) + '</div>'


def _validation_details(match, audit_link=""):
    """Present effective validation settings; implementation metadata stays in the audit."""
    pairs = re.findall(r"<li>\s*<strong>(.*?)</strong>:\s*(.*?)</li>", match[1], re.S)
    params = {_text(key): _text(value) for key, value in pairs}
    try:
        nested = ast.literal_eval(params.get("nested_cv", "None"))
    except (ValueError, SyntaxError, RecursionError):
        return match[0]
    if not isinstance(nested, dict) or not {"outer_folds", "inner_folds"} <= nested.keys():
        return match[0]
    outer = escape(str(nested["outer_folds"]))
    inner = escape(str(nested["inner_folds"]))
    sampled = escape(str(nested.get("evaluated_inner_folds", nested["inner_folds"])))
    steps = [
        ("Check model settings", f"Within each outer training set, evaluate {sampled} of {inner} inner splits. "
         "The average inner score is used to compare model settings."),
        ("Measure performance", f"Refit on the full outer training set, then predict the held-out rows. "
         f"Repeat across {outer} outer folds. The reported score is the mean of their scores."),
        ("Build the ensemble", "Combine the held-out outer predictions to select models and their weights."),
    ]
    result = '<h2>Validation</h2><div class="mljar-validation">'
    result += f'<p><strong>{outer}-fold nested cross-validation</strong></p>'
    if "training_rows" in nested:
        result += '<p>' + escape(str(nested["training_rows"])) + ' training rows. Each outer fold holds out a separate part of the data for evaluation.</p>'
    result += '<ol>' + ''.join('<li><strong>' + title + '</strong><p>' + body + '</p></li>' for title, body in steps) + '</ol>'
    labels = {"shuffle": "Shuffle rows before splitting", "stratify": "Preserve class proportions", "random_seed": "Split seed", "repeats": "Repetitions"}
    settings = []
    for key, label in labels.items():
        if key in params:
            value = {"True": "Yes", "False": "No"}.get(params[key], params[key])
            settings.append('<div><dt>' + label + '</dt><dd>' + escape(value) + '</dd></div>')
    if "inner_sampling_seed" in nested:
        settings.append('<div><dt>Inner split sampling seed</dt><dd>' + escape(str(nested["inner_sampling_seed"])) + '</dd></div>')
    result += '<details class="mljar-validation-details"><summary>Validation details</summary><dl>' + ''.join(settings) + '</dl>'
    if audit_link:
        result += ('<div class="mljar-validation-audit">' + audit_link
                   + '<p>Detailed split and refit information for reproducibility.</p></div>')
    result += '</details></div>'
    return result


def _model_overview(content):
    score = re.search(r'<p>Mean (outer-fold|fold) ([^:]+): <strong>([^<]+)</strong>\.</p>', content)
    time = re.search(r'<h2>Training time</h2>\s*<p>([\d.]+) seconds</p>', content)
    validation = re.search(r'<strong>(\d+)-fold nested cross-validation</strong>', content)
    if not score or not time:
        return content
    stats = [(_metric_label(score[2]), score[3])]
    if validation:
        stats.append(('Validation', validation[1] + '-fold nested CV'))
    stats.append(('Training time', time[1] + ' s'))
    summary = '<div class="mljar-summary">' + ''.join(
        '<div class="mljar-stat"><span class="mljar-stat-k">' + escape(label)
        + '</span><span class="mljar-stat-v">' + escape(value) + '</span></div>'
        for label, value in stats) + '</div>'
    content = content.replace(score[0], '').replace(time[0], '')
    # Keep metric-specific notes (e.g. F1 averaging) while avoiding a repeated plain metric name.
    content = re.sub(r'<h2>Optimized metric</h2>\s*<p>' + re.escape(score[2]) + r'</p>', '', content)
    content = re.sub(r'<p>Inner CV ranks candidates; untouched outer predictions determine ensemble weights\. Learning curves are retained under each outer fold\'s inner model\.</p>', '', content)
    algorithm = re.search(r'<h2>(.*?)</h2>\s*(?=<ul>)', content, re.S)
    if algorithm:
        content = content.replace(algorithm[0], '<h2>Hyperparameters</h2>\n', 1)
        content = re.sub(r'(<h1>.*?</h1>)', lambda m: '<p class="mljar-model-type">' + escape(_text(algorithm[1])) + '</p>' + m[0] + summary, content, count=1, flags=re.S)
    else:
        content = re.sub(r'(</h1>)', lambda m: m[0] + summary, content, count=1)
    return content


def style_report_content(content, main=False):
    """Style generated Markdown HTML without changing scores or navigation."""
    summaries = []

    def table(match):
        rendered, summary = _format_table(match[0], leaderboard=main)
        if summary:
            summaries.append(summary)
        return rendered

    content = re.sub(r"<table\b[^>]*>.*?</table>", table, content, flags=re.S)
    if summaries:
        content = re.sub(r"(</h1>)", lambda match: match[0] + summaries[0], content, count=1)
    if not main:
        audit = re.search(r'<p>(<a\b[^>]*>)Split and refit audit</a>\.</p>', content)
        audit_link = (audit[1][:-1] + ' download>Download validation audit (JSON)</a>') if audit else ""
        content = re.sub(r'<h2>Validation</h2>\s*<ul>(.*?)</ul>',
                         lambda match: _validation_details(match, audit_link), content, flags=re.S)
        if audit and 'class="mljar-validation-audit"' in content:
            content = content.replace(audit[0], '', 1)
        content = _model_overview(content)
        content = re.sub(r"<ul>(.*?)</ul>", _format_params, content, flags=re.S)
        content = content.replace('<h1>Summary of ', '<h1>')
        content = re.sub(r'<p>(<a\b[^>]*>)(?:&lt;&lt;|<<) Go back</a></p>',
                         r'<p class="mljar-back">\1<svg class="mljar-back-icon" xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m12 19-7-7 7-7M5 12h14"/></svg><span>Back to leaderboard</span></a></p>', content)
        content = re.sub(r'(<h1>.*?</h1>)\s*(<p class="mljar-back">.*?</p>)',
                         r'\2\n\1', content, count=1, flags=re.S)
        back = re.search(r'<p class="mljar-back">.*?</p>', content, re.S)
        if back:
            content = back[0] + content[:back.start()] + content[back.end():]
    return content


REPORT_STYLE = """
.mljar-automl-report {
    --mr-text: #1D1D1F;
    --mr-text-2: #3A3A3C;
    --mr-muted: #6E6E73;
    --mr-fill: #F0F0F3;
    --mr-panel: #FAFAFB;
    --mr-hairline: rgba(0, 0, 0, 0.08);
    --mr-hairline-soft: rgba(0, 0, 0, 0.06);
    --mr-accent: #007AA3;
    --mr-brand: #0099CC;
    box-sizing: border-box;
    max-width: 1040px;
    padding: 24px 28px 40px;
    border-radius: 12px;
    background: #FFFFFF;
    color: var(--mr-text);
    /* System fonts only, nothing is downloaded: SF Pro on macOS, Segoe UI on
       Windows, the desktop font (e.g. Ubuntu, Cantarell, Noto Sans) on Linux. */
    font-family: -apple-system, BlinkMacSystemFont, system-ui, "Segoe UI", Roboto,
        Ubuntu, Cantarell, "Noto Sans", "Helvetica Neue", Arial, sans-serif;
    font-size: 14px;
    line-height: 1.5;
    text-align: left;
    -webkit-font-smoothing: antialiased;
}

.mljar-automl-report * {
    box-sizing: border-box;
}

.mljar-automl-report .mljar-report-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 0 0 18px;
    font-size: 13px;
    color: var(--mr-muted);
}
.mljar-automl-report .mljar-report-brand img {
    width: 28px;
    height: 28px;
    margin: 0;
    border-radius: 50%;
}
.mljar-automl-report .mljar-report-brand b {
    font-weight: 600;
    color: var(--mr-text);
}

.mljar-automl-report h1 {
    margin: 4px 0 10px;
    padding: 0;
    border: 0;
    font-size: 22px;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: -0.01em;
    color: var(--mr-text);
}
.mljar-automl-report h2 {
    margin: 32px 0 10px;
    padding: 0;
    border: 0;
    font-size: 16px;
    font-weight: 600;
    line-height: 1.3;
    color: var(--mr-text);
}
.mljar-automl-report h3 {
    margin: 24px 0 8px;
    padding: 0;
    border: 0;
    font-size: 14px;
    font-weight: 600;
    line-height: 1.3;
    color: var(--mr-text);
}

.mljar-automl-report p {
    max-width: 760px;
    margin: 0 0 10px;
    text-align: left;
    color: var(--mr-text-2);
}
.mljar-automl-report strong {
    font-weight: 600;
    color: var(--mr-text);
}

.mljar-automl-report a,
.mljar-automl-report a:link,
.mljar-automl-report a:visited {
    font-weight: 500;
    color: var(--mr-accent);
    text-decoration: none;
}
.mljar-automl-report a:hover {
    text-decoration: underline;
}
.mljar-automl-report a[href],
.mljar-automl-report a[onclick] {
    cursor: pointer;
}

.mljar-automl-report ul {
    margin: 0 0 12px;
    padding-left: 20px;
}
.mljar-automl-report li {
    margin: 3px 0;
    color: var(--mr-text-2);
    overflow-wrap: anywhere;
}

.mljar-automl-report blockquote {
    max-width: 760px;
    margin: 0 0 18px;
    padding: 10px 14px;
    border: 0;
    border-radius: 10px;
    background: var(--mr-fill);
    font-size: 13px;
}
.mljar-automl-report blockquote p {
    margin: 0;
    color: var(--mr-text-2);
}

.mljar-automl-report .mljar-back {
    margin: 0 0 8px;
    font-size: 13px;
}
.mljar-automl-report .mljar-back:last-child {
    margin: 28px 0 0;
}
.mljar-automl-report .mljar-back a {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 10px;
    margin-left: -10px;
    border-radius: 8px;
    text-decoration: none;
}
.mljar-automl-report .mljar-back a:hover {
    background: var(--mr-fill);
}
.mljar-automl-report .mljar-back-icon {
    flex-shrink: 0;
}

/* Tables */
.mljar-automl-report .mljar-table-wrap {
    width: fit-content;
    max-width: 100%;
    margin: 8px 0 16px;
    overflow-x: auto;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 0 0 1px var(--mr-hairline), 0 1px 2px rgba(0, 0, 0, 0.03);
}
.mljar-automl-report .styled-table {
    margin: 0;
    border: 0;
    border-collapse: collapse;
    border-spacing: 0;
    table-layout: auto;
    font-family: inherit;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
    color: var(--mr-text);
}
.mljar-automl-report .mljar-leaderboard,
.mljar-automl-report .mljar-leaderboard > .styled-table {
    width: 100%;
}
.mljar-automl-report .mljar-leaderboard {
    max-width: 760px;
}
.mljar-automl-report .styled-table thead {
    border: 0;
    background: var(--mr-panel);
}
.mljar-automl-report .styled-table th {
    padding: 9px 14px;
    border: 0;
    border-bottom: 1px solid var(--mr-hairline-soft);
    background: var(--mr-panel);
    font-size: 12px;
    font-weight: 600;
    line-height: 1.3;
    color: var(--mr-muted);
    white-space: nowrap;
    vertical-align: bottom;
}
.mljar-automl-report .styled-table td {
    padding: 10px 14px;
    border: 0;
    border-top: 1px solid var(--mr-hairline-soft);
    line-height: 1.3;
    white-space: nowrap;
    vertical-align: middle;
}
.mljar-automl-report .styled-table tbody tr:first-child td {
    border-top: 0;
}
.mljar-automl-report .styled-table tbody tr:nth-child(n) {
    background: #FFFFFF;
}
.mljar-automl-report .styled-table tbody tr:nth-child(n):hover {
    background: #F7F8FA;
}
.mljar-automl-report .styled-table tbody tr.mljar-best-row:nth-child(n) {
    background: #EFF8FB;
}
.mljar-automl-report .styled-table .mljar-model-row {
    cursor: pointer;
}
.mljar-automl-report .styled-table .mljar-model-row:focus-visible {
    outline: 2px solid var(--mr-accent);
    outline-offset: -2px;
}
.mljar-automl-report .styled-table a.mljar-model-name {
    color: #000000;
    font-weight: 700;
    text-decoration: none;
}
.mljar-automl-report .mljar-best-badge {
    display: inline-flex;
    align-items: center;
    height: 20px;
    padding: 0 8px;
    border-radius: 10px;
    background: #D7EEF6;
    font-size: 11.5px;
    font-weight: 600;
    color: #00668A;
}

/* Parameter lists */
.mljar-automl-report .mljar-params {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr));
    gap: 0 32px;
    max-width: 760px;
    margin: 8px 0 16px;
    padding: 14px 16px;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 0 0 1px var(--mr-hairline);
}
.mljar-automl-report .mljar-param {
    min-width: 0;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding: 10px 0;
    border-bottom: 1px solid var(--mr-hairline-soft);
}
.mljar-automl-report .mljar-param--wide {
    grid-column: 1 / -1;
    flex-direction: column;
}
.mljar-automl-report .mljar-param-k {
    font-size: 12px;
    color: var(--mr-muted);
    overflow-wrap: anywhere;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}
.mljar-automl-report .mljar-param-v {
    font-size: 13px;
    color: var(--mr-text);
    overflow-wrap: anywhere;
}
.mljar-automl-report .mljar-param-dict {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 18px;
    margin-top: 2px;
}
.mljar-automl-report .mljar-subparam {
    white-space: nowrap;
}
.mljar-automl-report .mljar-model-type {
    color: var(--mr-muted);
    font-size: 13px;
    font-weight: 600;
    margin: 12px 0 2px;
}
.mljar-automl-report .mljar-validation {
    max-width: 760px;
    padding: 16px 20px;
    border: 1px solid var(--mr-hairline);
    border-radius: 12px;
}
.mljar-automl-report .mljar-validation p {
    margin: 0 0 10px;
}
.mljar-automl-report .mljar-validation ol {
    padding-left: 22px;
    margin: 16px 0;
}
.mljar-automl-report .mljar-validation li {
    padding-left: 6px;
    margin: 12px 0;
}
.mljar-automl-report .mljar-validation li p {
    color: var(--mr-muted);
    margin: 4px 0 0;
}
.mljar-automl-report .mljar-validation summary {
    cursor: pointer;
    color: var(--mr-accent);
    font-weight: 600;
}
.mljar-automl-report .mljar-validation dl > div {
    display: flex;
    justify-content: space-between;
    gap: 16px;
    padding: 6px 0;
}
.mljar-automl-report .mljar-validation dd {
    margin: 0;
}
.mljar-automl-report .mljar-validation-details {
    padding-top: 12px;
    border-top: 1px solid var(--mr-hairline-soft);
}
.mljar-automl-report .mljar-validation-details dl {
    margin: 12px 0;
}
.mljar-automl-report .mljar-validation-audit {
    border-top: 1px solid var(--mr-hairline-soft);
    padding-top: 12px;
}
.mljar-automl-report .mljar-validation-audit p {
    color: var(--mr-muted);
    font-size: 12px;
    margin: 4px 0 0;
}

/* Charts */
.mljar-automl-report img.mljar-figure {
    display: block;
    width: 100%;
    max-width: 760px;
    height: auto;
    margin: 8px 0 16px;
    padding: 12px;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 0 0 1px var(--mr-hairline);
}
.mljar-automl-report .mljar-svg {
    max-width: 100%;
    margin: 8px 0 16px;
    padding: 12px;
    overflow-x: auto;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 0 0 1px var(--mr-hairline);
}
.mljar-automl-report .mljar-svg svg {
    max-width: 100%;
    height: auto;
}

/* Summary tiles above the leaderboard */
.mljar-automl-report .mljar-summary {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 10px;
    max-width: 760px;
    margin: 6px 0 16px;
}
.mljar-automl-report .mljar-stat {
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 2px;
    padding: 12px 14px;
    border-radius: 12px;
    background: #FFFFFF;
    box-shadow: 0 0 0 1px var(--mr-hairline);
}
.mljar-automl-report .mljar-stat-k {
    font-size: 12px;
    color: var(--mr-muted);
}
.mljar-automl-report .mljar-stat-v {
    overflow: hidden;
    font-size: 20px;
    font-weight: 600;
    line-height: 1.3;
    letter-spacing: -0.01em;
    font-variant-numeric: tabular-nums;
    color: var(--mr-text);
    white-space: nowrap;
    text-overflow: ellipsis;
}
.mljar-automl-report .styled-table .mljar-best-badge {
    margin-left: 8px;
    vertical-align: 1px;
}
.mljar-automl-report .mljar-na {
    color: #AEAEB2;
}
"""
REPORT_BRAND_LOGO = (
    'data:image/png;base64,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'
    'FUAwBRSwrnfZ3+2QAAAABJRU5ErkJggg=='
)
