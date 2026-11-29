"""Plot stage-3 embedding Jacobians and compare with unchanged stage-2 CSVs.

No inference is rerun. Repeats in stage 2 are averaged within each user first.
All output is written to a fresh directory; existing artifacts are never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, String
from reportlab.lib.colors import HexColor, white

from generative_recommenders_pl.scripts.plot_controlled_robustness import register_fonts

BLUE, ORANGE, GREEN, PURPLE = '#2563eb', '#d97706', '#059669', '#7c3aed'
METRICS = ['sigma_max_raw', 'sigma_max_centered']


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def mean_ci(values, repeats: int, seed: int):
    values = np.asarray(values, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('A summary contains no finite observations')
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [.025, .975])
    return dict(mean=float(values.mean()), median=float(np.median(values)),
                ci_low=float(low), ci_high=float(high), minimum=float(values.min()),
                maximum=float(values.max()), n_users=len(values))


def summarize(frame, group_columns, metrics, repeats, seed):
    rows = []
    grouper = group_columns[0] if len(group_columns) == 1 else group_columns
    for key, group in frame.groupby(grouper, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_columns, key))
        for metric in metrics:
            row.update({f'{metric}_{name}': value for name, value in mean_ci(group[metric], repeats, seed).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def validate_inputs(singular, finite, cohort):
    required = {'user_index', 'user_id', 'history_length', 'distance_from_end',
                'position_index', 'sigma_max_raw', 'sigma_max_centered', 'embedding_norm'}
    missing = required - set(singular.columns)
    if missing:
        raise ValueError(f'Missing singular-values columns: {sorted(missing)}')
    indices = set(int(u['user_index']) for u in cohort)
    if set(singular.user_index) != indices:
        raise ValueError('The singular-value users do not match manifest cohort')
    for index, group in singular.groupby('user_index'):
        if len(group) != 10 or set(group.distance_from_end) != set(range(10)):
            raise ValueError(f'User {index} does not have ten unique last positions')
        if not (group.position_index == group.history_length - 1 - group.distance_from_end).all():
            raise ValueError('Position convention is inconsistent')
    values = singular[METRICS + ['embedding_norm']].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Singular values and embedding norms must be finite and nonnegative')
    if (singular.sigma_max_centered > singular.sigma_max_raw * (1 + 1e-8) + 1e-10).any():
        raise ValueError('Centering should not increase spectral norm')
    required_fd = {'user_index', 'distance_from_end', 'direction_index', 'relative_step',
                   'absolute_step', 'raw_relative_l2_error', 'centered_relative_l2_error'}
    if not required_fd <= set(finite.columns) or not len(finite):
        raise ValueError('Finite-difference CSV is incomplete or empty')
    fd_values = finite[['relative_step', 'absolute_step', 'raw_relative_l2_error',
                        'centered_relative_l2_error']].to_numpy(float)
    if not np.isfinite(fd_values).all() or (fd_values[:, :2] <= 0).any() or (fd_values[:, 2:] < 0).any():
        raise ValueError('Invalid finite-difference steps or errors')
    if not set(finite.user_index) <= indices:
        raise ValueError('Finite-difference users are outside selected cohort')
    finite_keys = ['user_index', 'distance_from_end', 'direction_index', 'relative_step']
    if 'dtype' in finite:
        finite_keys.insert(0, 'dtype')
    if finite.duplicated(finite_keys).any():
        raise ValueError('Duplicated finite-difference measurements')


def chart(*, title, y_title, series, domain=None, faint=None, log_axes=False):
    """Simple vector chart: positional plots use 10..1; FD plots log-log axes."""
    register_fonts()
    width, height = 1080, 500
    left, right, bottom = 95, 1030, 78
    legend_rows = math.ceil(len(series) / 2)
    top = height - 66 - 20 * legend_rows
    drawing = Drawing(width, height)
    drawing.add(String(width / 2, height - 25, title, textAnchor='middle',
                       fontName='StudyBold', fontSize=16, fillColor=HexColor('#17212b')))
    for i, item in enumerate(series):
        x, y = left + (i % 2) * 470, height - 49 - 20 * (i // 2)
        color = HexColor(item['color'])
        drawing.add(Line(x, y, x + 24, y, strokeColor=color, strokeWidth=2,
                         strokeDashArray=[5, 3] if item.get('dashed') else None))
        drawing.add(String(x + 31, y - 3, item['label'], fontName='StudyRegular', fontSize=10))
    drawing.add(String(left, top + 10, y_title, fontName='StudyRegular', fontSize=10,
                       fillColor=HexColor('#475569')))
    series_values = [point[1] for item in series for point in item['points']]
    for item in series:
        series_values.extend(bound for point in item['points'] if len(point) > 2 for bound in point[2:4])
    if faint:
        series_values.extend(point[1] for line in faint for point in line)
    if log_axes:
        values = [max(value, 1e-18) for value in series_values]
        ymin, ymax = math.floor(math.log10(min(values))), math.ceil(math.log10(max(values)))
        if ymin == ymax:
            ymin -= 1
            ymax += 1
        xvals = [math.log10(point[0]) for item in series for point in item['points']]
        xmin, xmax = min(xvals), max(xvals)
        if xmin == xmax:
            xmin -= 1
            xmax += 1
        def xp(value):
            return left + (right - left) * (math.log10(value) - xmin) / (xmax - xmin)
        def yp(value):
            return bottom + (top - bottom) * (math.log10(max(value, 1e-18)) - ymin) / (ymax - ymin)
        yticks = [(10.0 ** i, f'1e{i}') for i in range(ymin, ymax + 1)]
        xticks = [(10.0 ** i, f'1e{i}') for i in range(math.ceil(xmin), math.floor(xmax) + 1)]
        x_title = 'Relative step h / ||e_j||_2'
    else:
        ymin, ymax = domain if domain else (0.0, max(series_values) * 1.12)
        if ymin == ymax:
            ymax = ymin + 1
        def xp(value):
            return left + (right - left) * (9 - value) / 9
        def yp(value):
            return bottom + (top - bottom) * (value - ymin) / (ymax - ymin)
        yticks = [(value, f'{value:.3g}') for value in np.linspace(ymin, ymax, 6)]
        xticks = [(distance, str(distance + 1)) for distance in range(9, -1, -1)]
        x_title = 'Position from end (1 = last)'
    for value, label in yticks:
        y = yp(value)
        drawing.add(Line(left, y, right, y, strokeColor=HexColor('#d9e2ef'), strokeWidth=.6))
        drawing.add(String(left - 10, y - 3, label, textAnchor='end',
                           fontName='StudyRegular', fontSize=10, fillColor=HexColor('#475569')))
    for value, label in xticks:
        x = xp(value)
        drawing.add(String(x, bottom - 22, label, textAnchor='middle',
                           fontName='StudyRegular', fontSize=10, fillColor=HexColor('#475569')))
    drawing.add(Line(left, bottom, left, top, strokeColor=HexColor('#94a3b8'), strokeWidth=.7))
    drawing.add(Line(left, bottom, right, bottom, strokeColor=HexColor('#94a3b8'), strokeWidth=.7))
    drawing.add(String((left + right) / 2, 20, x_title, textAnchor='middle',
                       fontName='StudyRegular', fontSize=11, fillColor=HexColor('#475569')))
    if faint:
        for line in faint:
            for previous, point in zip(line, line[1:]):
                drawing.add(Line(xp(previous[0]), yp(previous[1]), xp(point[0]), yp(point[1]),
                                 strokeColor=HexColor('#cbd5e1'), strokeWidth=.65))
    for item in series:
        color = HexColor(item['color'])
        points = item['points']
        for previous, point in zip(points, points[1:]):
            drawing.add(Line(xp(previous[0]), yp(previous[1]), xp(point[0]), yp(point[1]),
                             strokeColor=color, strokeWidth=2,
                             strokeDashArray=[5, 3] if item.get('dashed') else None))
        for point in points:
            x, y = xp(point[0]), yp(point[1])
            if len(point) > 2:
                for bound in point[2:4]:
                    by = yp(bound)
                    drawing.add(Line(x - 3, by, x + 3, by, strokeColor=color, strokeWidth=.8))
                drawing.add(Line(x, yp(point[2]), x, yp(point[3]), strokeColor=color, strokeWidth=.8))
            drawing.add(Circle(x, y, 3.3, fillColor=white, strokeColor=color, strokeWidth=1.8))
    return drawing


def points(summary, metric, *, ci=True):
    return [(int(row.distance_from_end), float(getattr(row, f'{metric}_mean')),
             float(getattr(row, f'{metric}_ci_low')), float(getattr(row, f'{metric}_ci_high')))
            if ci else (int(row.distance_from_end), float(getattr(row, f'{metric}_mean')))
            for row in summary.sort_values('distance_from_end', ascending=False).itertuples()]


def render_figure(output, name, drawing, executable):
    svg, pdf = output / f'{name}.svg', output / f'{name}.pdf'
    renderSVG.drawToFile(drawing, str(svg))
    svg.write_text(svg.read_text(encoding='utf-8').replace('font-family: StudyRegular', 'font-family: Arial')
                   .replace('font-family: StudyBold', 'font-family: Arial; font-weight: bold'), encoding='utf-8')
    renderPDF.drawToFile(drawing, str(pdf))
    if executable:
        subprocess.run([executable, '-r', '150', '-singlefile', '-png', str(pdf), str(output / name)],
                       check=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('outputs/sensitivity/stage3/full'))
    parser.add_argument('--stage2-dir', type=Path, default=Path('outputs/robustness/stage2'))
    parser.add_argument('--validation-dir', type=Path, help='Directory containing finite_differences.csv; defaults to --input-dir')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--bootstrap-repeats', type=int, default=5000)
    parser.add_argument('--bootstrap-seed', type=int, default=42)
    parser.add_argument('--pdftoppm', default='pdftoppm')
    args = parser.parse_args()
    if args.bootstrap_repeats <= 0:
        parser.error('--bootstrap-repeats must be positive')
    output = args.output_dir or args.input_dir / 'plots'
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} is not empty; choose a fresh --output-dir')
    paths = {name: args.input_dir / name for name in ['manifest.json', 'singular_values.csv', 'finite_differences.csv']}
    paths['finite_differences.csv'] = (args.validation_dir or args.input_dir) / 'finite_differences.csv'
    float32_path = (args.validation_dir or args.input_dir) / 'finite_differences_float32.csv'
    if float32_path.exists():
        paths['finite_differences_float32.csv'] = float32_path
    paths['stage2_controlled_results.csv'] = args.stage2_dir / 'controlled_results.csv'
    hashes = {name: file_sha256(path) for name, path in paths.items()}
    manifest = json.loads(paths['manifest.json'].read_text(encoding='utf-8-sig'))
    singular = pd.read_csv(paths['singular_values.csv'])
    finite = pd.read_csv(paths['finite_differences.csv'])
    if 'finite_differences_float32.csv' in paths:
        finite = pd.concat([finite, pd.read_csv(paths['finite_differences_float32.csv'])], ignore_index=True)
    cohort = manifest['cohort']
    validate_inputs(singular, finite, cohort)
    selected_users = set(singular.user_index)
    singular_summary = summarize(singular, ['distance_from_end'], METRICS, args.bootstrap_repeats, args.bootstrap_seed)
    frame = pd.read_csv(paths['stage2_controlled_results.csv'])
    frame = frame.loc[(frame.mask_mode == 'fixed_original') & frame.distance_from_end.between(0, 9)
                      & frame.perturbation_type.isin(['replace_random', 'delete'])].copy()
    user_means = frame.groupby(['perturbation_type', 'distance_from_end', 'user_index'], sort=True).topk_overlap.mean().reset_index()
    counts = frame.groupby(['perturbation_type', 'distance_from_end', 'user_index']).size()
    for (kind, _, _), count in counts.items():
        if count != (5 if kind == 'replace_random' else 1):
            raise ValueError('Stage 2 does not contain the expected repeats')
    comparison_parts = []
    cohorts = [('matched', selected_users), ('stage2_all', set(user_means.user_index))]
    for label, users in cohorts:
        selected = user_means.loc[user_means.user_index.isin(users)]
        for (_, _), group in selected.groupby(['perturbation_type', 'distance_from_end']):
            if set(group.user_index) != users:
                raise ValueError(f'Incomplete stage-2 cohort for {label}')
        summary = summarize(selected, ['perturbation_type', 'distance_from_end'], ['topk_overlap'], args.bootstrap_repeats, args.bootstrap_seed)
        summary['cohort'] = label
        comparison_parts.append(summary)
    comparison = pd.concat(comparison_parts, ignore_index=True)
    last = singular.loc[singular.distance_from_end == 0].set_index('user_index')
    penultimate = singular.loc[singular.distance_from_end == 1].set_index('user_index')
    paired = pd.DataFrame(index=sorted(selected_users))
    paired.index.name = 'user_index'
    paired['user_id'] = last.user_id
    for metric in METRICS:
        paired[f'{metric}_last'] = last[metric]
        paired[f'{metric}_penultimate'] = penultimate[metric]
        paired[f'{metric}_difference'] = last[metric] - penultimate[metric]
        if (penultimate[metric] <= 0).any():
            raise ValueError('A penultimate norm is zero; ratio is undefined')
        paired[f'{metric}_ratio'] = last[metric] / penultimate[metric]
    for kind in ['replace_random', 'delete']:
        selected = user_means.loc[(user_means.perturbation_type == kind) & user_means.user_index.isin(selected_users)]
        pivot = selected.pivot(index='user_index', columns='distance_from_end', values='topk_overlap')
        paired[f'{kind}_overlap_last'] = pivot[0]
        paired[f'{kind}_overlap_penultimate'] = pivot[1]
        paired[f'{kind}_overlap_difference'] = pivot[0] - pivot[1]
    pair_summary = []
    for column in paired.columns:
        if column.endswith(('_difference', '_ratio')):
            pair_summary.append({'quantity': column, **mean_ci(paired[column], args.bootstrap_repeats, args.bootstrap_seed)})
    if 'dtype' not in finite:
        finite['dtype'] = 'unspecified'
    fd_summary = finite.groupby(['dtype', 'relative_step']).agg(
        raw_error_median=('raw_relative_l2_error', 'median'), raw_error_max=('raw_relative_l2_error', 'max'),
        centered_error_median=('centered_relative_l2_error', 'median'), centered_error_max=('centered_relative_l2_error', 'max'),
        n_checks=('centered_relative_l2_error', 'size')).reset_index()
    figures = {}
    faint = [[(int(row.distance_from_end), float(row.sigma_max_centered)) for row in group.sort_values('distance_from_end', ascending=False).itertuples()]
             for _, group in singular.groupby('user_index')]
    figures['centered_sigma_profile'] = chart(title='Чувствительность по embeddings: центрированные logits',
        y_title='Largest singular value', faint=faint,
        series=[dict(label=f'Среднее по {len(selected_users)} пользователям; 95% bootstrap CI', color=BLUE,
                     points=points(singular_summary, 'sigma_max_centered'))])
    figures['raw_centered_sigma'] = chart(title='Максимальные сингулярные числа до и после центрирования',
        y_title='Largest singular value', series=[
            dict(label='Центрированные logits', color=BLUE, points=points(singular_summary, 'sigma_max_centered')),
            dict(label='Исходные logits', color=ORANGE, points=points(singular_summary, 'sigma_max_raw'))])
    overlap_series = []
    for kind, name, color in [('replace_random', 'Замена фильма', ORANGE), ('delete', 'Удаление фильма', GREEN)]:
        for label, users in cohorts:
            selected = comparison.loc[(comparison.perturbation_type == kind) & (comparison.cohort == label)]
            overlap_series.append(dict(label=f'{name}: {len(users)} пользователей', color=color,
                dashed=label == 'stage2_all', points=points(selected, 'topk_overlap', ci=False)))
    figures['top10_overlap_comparison'] = chart(title='Top-10 overlap второго этапа: совпадающая и полная группы',
        y_title='Top-10 overlap (fixed original candidate mask)', domain=(0, 1.05), series=overlap_series)
    norm_rows = []
    sigma_last = float(singular_summary.loc[singular_summary.distance_from_end == 0, 'sigma_max_centered_mean'].iloc[0])
    if sigma_last <= 0:
        raise ValueError('Cannot normalize a zero last-position spectral norm')
    norm_series = [dict(label='Среднее sigma / среднее sigma последней позиции', color=BLUE,
        points=[(int(row.distance_from_end), float(row.sigma_max_centered_mean) / sigma_last)
                for row in singular_summary.sort_values('distance_from_end', ascending=False).itertuples()])]
    for row in singular_summary.itertuples():
        norm_rows.append(dict(series='centered_sigma', cohort='matched', distance_from_end=int(row.distance_from_end),
                              normalized_mean=float(row.sigma_max_centered_mean) / sigma_last, denominator=sigma_last))
    for kind, name, color in [('replace_random', 'Замена фильма', ORANGE), ('delete', 'Удаление фильма', GREEN)]:
        selected = comparison.loc[(comparison.perturbation_type == kind) & (comparison.cohort == 'matched')]
        denominator = 1 - float(selected.loc[selected.distance_from_end == 0, 'topk_overlap_mean'].iloc[0])
        if denominator <= 0:
            raise ValueError('Cannot normalize zero last-position recommendation change')
        norm_series.append(dict(label=f'(1 - overlap) / значение последней: {name.lower()}', color=color,
            points=[(int(row.distance_from_end), (1 - float(row.topk_overlap_mean)) / denominator)
                    for row in selected.sort_values('distance_from_end', ascending=False).itertuples()]))
        for row in selected.itertuples():
            norm_rows.append(dict(series=f'1_minus_overlap_{kind}', cohort='matched', distance_from_end=int(row.distance_from_end),
                normalized_mean=(1 - float(row.topk_overlap_mean)) / denominator, denominator=denominator))
    figures['normalized_profile_comparison'] = chart(title='Форма профилей на одной группе: нормировка по последней позиции',
        y_title='Mean sensitivity / its last-position mean (different metrics)', series=norm_series)
    fd_series = []
    for precision_index, (precision, group) in enumerate(fd_summary.groupby('dtype', sort=True)):
        color = [ORANGE, BLUE, GREEN, PURPLE][precision_index % 4]
        for column, label, dashed in [
            ('centered_error_median', 'медиана ошибок', False),
            ('centered_error_max', 'максимум ошибок', True)]:
            fd_series.append(dict(label=f'{precision}: {label}, центрированные logits', color=color, dashed=dashed,
                points=[(float(row.relative_step), float(getattr(row, column)))
                        for row in group.sort_values('relative_step').itertuples()]))
    figures['finite_difference_errors'] = chart(title='Проверка производных центральными конечными разностями',
        y_title='Relative L2 error (centered logits)', series=fd_series, log_axes=True)
    output.mkdir(parents=True, exist_ok=True)
    singular_summary.to_csv(output / 'singular_values_summary.csv', index=False)
    user_means.to_csv(output / 'stage2_overlap_by_user.csv', index=False)
    comparison.to_csv(output / 'stage2_overlap_summary.csv', index=False)
    paired.reset_index().to_csv(output / 'last_vs_penultimate_by_user.csv', index=False)
    pd.DataFrame(pair_summary).to_csv(output / 'last_vs_penultimate_summary.csv', index=False)
    fd_summary.to_csv(output / 'finite_difference_summary.csv', index=False)
    pd.DataFrame(norm_rows).to_csv(output / 'normalized_profiles.csv', index=False)
    executable = shutil.which(args.pdftoppm)
    for name, drawing in figures.items():
        render_figure(output, name, drawing, executable)
    descriptions = {
        'centered_sigma_profile': 'Серые линии — отдельные пользователи. Цветная линия — среднее; отрезки — точечные 95%-е интервалы bootstrap по выбранным пользователям.',
        'raw_centered_sigma': 'Центрирование вычитает среднее по всем 3883 выходным logits. Сопоставляются нормы двух Якобианов в исходных единицах embeddings.',
        'top10_overlap_comparison': 'Сохранённые результаты второго этапа. Повторы сначала усреднены внутри пользователя. Пунктир — прежняя полная группа; сплошные линии — пользователи третьего этапа.',
        'normalized_profile_comparison': 'У каждого профиля среднее в позиции делится на его среднее в последней позиции. Это сравнение формы разных метрик: локальная производная и конечная замена/удаление не обязаны совпадать.',
        'finite_difference_errors': 'Медиана и максимум отдельно для каждой точности по сохранённым пользователям, позициям и случайным направлениям. Ошибки исходных logits также сохранены в CSV. Обе оси логарифмические. Нулевая ошибка отображается на уровне 1e-18.'}
    cards = ''.join(f'<section><h2>{html.escape(drawing_name.replace("_", " "))}</h2><img src="{drawing_name}.svg" alt="{drawing_name}"><p>{descriptions[drawing_name]}</p><p><a href="{drawing_name}.pdf">PDF</a>' +
                    (f' · <a href="{drawing_name}.png">PNG</a>' if executable else '') + '</p></section>' for drawing_name in figures)
    gallery = ('<!doctype html><html lang="ru"><meta charset="utf-8"><title>GenRec HSTU: этап 3</title>'
        '<style>body{font-family:Arial,sans-serif;background:#f3f6fa;color:#17212b;margin:30px}main{max-width:1160px;margin:auto}'
        'section{background:white;border:1px solid #d8e1ec;padding:22px;margin:24px 0}img{width:100%;height:auto}p{line-height:1.55}</style>'
        '<main><h1>Якобианы по embeddings: третий этап</h1>'
        f'<p>Выбрано {len(selected_users)} пользователей из прежней группы. 1 — последний фильм, 10 — десятый от конца. '
        'Модель и временные метки фиксированы. Logits центрируются по полному каталогу без маски кандидатов.</p>'
        '<p>Bootstrap: 5000 повторов по умолчанию; интервалы условны на выбранной модели и небольшой группе. '
        'Это разведочный расчёт, а не вывод обо всех пользователях.</p>' + cards +
        '<h2>Численные таблицы</h2>' + ''.join(f'<p><a href="{p}">{p}</a></p>' for p in [
            'singular_values_summary.csv', 'stage2_overlap_summary.csv', 'last_vs_penultimate_by_user.csv',
            'last_vs_penultimate_summary.csv', 'finite_difference_summary.csv', 'normalized_profiles.csv']) + '</main></html>')
    (output / 'embedding_sensitivity_plots.html').write_text(gallery, encoding='utf-8')
    if any(file_sha256(paths[name]) != digest for name, digest in hashes.items()):
        raise AssertionError('An input file changed during plotting')
    metadata = dict(n_users=len(selected_users), selected_user_indices=sorted(int(i) for i in selected_users),
        input_sha256=hashes, script_sha256=file_sha256(Path(__file__)), bootstrap_seed=args.bootstrap_seed,
        bootstrap_repeats=args.bootstrap_repeats, bootstrap='pointwise percentile intervals over users after within-user repeat averaging',
        mask_mode_stage2='fixed_original', stage3_outputs='all unmasked catalogue logits, then centered over catalogue',
        profile_normalization='ratio of user means to last-position user mean, separately for each metric',
        png_rendered=bool(executable), finite_difference_zero_display_floor=1e-18,
        limitations=f'{len(selected_users)}-user exploratory cohort; local derivatives and finite discrete perturbations differ; intervals conditional on fixed checkpoint')
    (output / 'plot_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Created {len(figures)} figures and summaries for {len(selected_users)} users in {output}')


if __name__ == '__main__':
    main()
