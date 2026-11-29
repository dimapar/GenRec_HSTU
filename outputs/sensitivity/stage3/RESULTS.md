# Результаты третьего этапа

Исследуется чувствительность фиксированной модели HSTU к входным эмбеддингам. Для 20 воспроизводимо выбранных пользователей рассчитаны Якобианы последних десяти позиций. Проверка конечными разностями пройдена; среднее максимальное сингулярное число центрированного Якобиана возрастает с 8.5814 на предпоследней позиции до 28.4652 на последней.

## Отчёт и численные результаты

- Итоговая записка: [Markdown](sensitivity_note_restructured.md), [PDF](sensitivity_note_restructured.pdf).
- Пояснения к замечаниям второго этапа: [Markdown](stage2_clarifications.md), [PDF](stage2_clarifications.pdf); исходные численные сводки находятся в `stage2_audit/`.
- Индивидуальные сингулярные числа: [200 строк по пользователям и позициям](full/singular_values.csv).
- Проверка производных: [float64](validation_v1/finite_differences.csv), [float32](validation_v1/finite_differences_float32.csv), [итог проверки](validation_v1/validation_summary.json).
- [Сводки и графики](full/plots/embedding_sensitivity_plots.html). Рисунки итоговой записки находятся в `note_figures/`.
- [Независимый аудит исходного полного архива](independent_result_audit.json).
- Протокол, выбор пользователей, seeds и исторические SHA-256 сохранены в [manifest проверки](validation_v1/manifest.json) и [manifest полного расчёта](full/manifest.json).

Полные матрицы `full/jacobians/*.npz` сохранены локально и не включены в Git: 20 файлов занимают около 571 MiB. Исторический manifest полного расчёта оставлен без изменения и содержит также хеши этих локальных файлов. Его список выходов описывает исходный полный архив, а не только опубликованную часть. Небольшие таблицы эмбеддингов кандидатов NPY и идентификаторов JSON включены.

Логи, вывод тестов XML, неудачный предварительный запуск, черновики, локальная переписка и скрипты подготовки записок в публикацию не входят. Точный состав опубликованных результатов и их SHA-256 приведён в [publication_manifest.json](publication_manifest.json).

## Происхождение сохранённого расчёта

Сохранённые результаты не пересчитывались при подготовке публикации. Их manifest и JSON независимого аудита фиксируют исходный расчёт и его проверки.

Текущий `run_embedding_sensitivity.py` отличается от версии исходного расчёта двумя исправлениями переносимости: установка `CUBLAS_WORKSPACE_CONFIG` перед CUDA-операциями и нормализация разделителей пути checkpoint. Математический расчёт не изменён. Исторические хеши исходников в manifest не заменялись хешами новой версии. При подготовке к слиянию прошли все 43 теста, запуск CLI без локальных сборщиков отчётов и проверка детерминированного умножения матриц CUDA.

## Повторить расчёт

Команды выполняются из корня проекта в установленном окружении, с подготовленными данными и прежним checkpoint. Каталог `$OUT` должен быть новым. Для текущей версии кода сначала нужна новая проверка: полный расчёт не примет прежний `validation_v1`, поскольку проверяет хеши исходников.

```powershell
$PY = '.\.venv\Scripts\python.exe'
$OUT = 'outputs/sensitivity/stage3_repeat'

& $PY -X utf8 src/generative_recommenders_pl/scripts/run_embedding_sensitivity.py --mode validate --output-dir "$OUT/validation" --num-users 20 --cohort-seed 42 --device cuda
& $PY -X utf8 src/generative_recommenders_pl/scripts/run_embedding_sensitivity.py --mode full --output-dir "$OUT/full" --validation-dir "$OUT/validation" --num-users 20 --cohort-seed 42 --device cuda
& $PY -X utf8 src/generative_recommenders_pl/scripts/plot_embedding_sensitivity.py --input-dir "$OUT/full" --validation-dir "$OUT/validation"
& $PY -X utf8 -m pytest -q
```

Перед следующей командой следует проверить успешное завершение предыдущей. PNG дополнительно требуют `pdftoppm` в PATH; SVG и PDF графиков создаются без него. Готовые отчёты доступны в репозитории без локальных сборщиков PDF.
