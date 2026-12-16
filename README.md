# Stack Overflow Tag Prediction

[![Notebook CI](https://github.com/TrueWarriorI/stack-overflow-tag-prediction/actions/workflows/notebook.yml/badge.svg)](https://github.com/TrueWarriorI/stack-overflow-tag-prediction/actions/workflows/notebook.yml)

Модель предлагает до пяти тегов для вопроса по заголовку и тексту. В эксперименте сравниваются популярные теги, TF‑IDF + LinearSVC и DistilBERT на одном словаре из 2 626 тегов.

Открыть таблицы, графики, разбор редких тегов и пример работы автотеггера можно прямо на GitHub. [Jupyter Notebook](notebooks/stack_overflow_tags.ipynb)

## Запуск ноутбука

Из корня репозитория установите проверенное окружение на Python 3.13 и откройте JupyterLab.

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyter lab
```

Откройте `notebooks/stack_overflow_tags.ipynb` и выполните все ячейки. Режим `report` читает агрегированные метрики из репозитория. Чтобы пересчитать результаты, запустите `python download.py` и выберите `MODE = "reproduce"`. Для обучения DistilBERT дополнительно установите `requirements-bert.txt` и задайте `RUN_DISTILBERT = True`. Ноутбук сверяет SHA‑256 сплитов и сохраняет свои прогоны в `artifacts/notebook/`.

GitHub Actions выполняет ноутбук в режиме отчёта после пушей и при открытии или обновлении pull request.

## Problem

У каждого вопроса несколько правильных тегов. Одни обозначают язык или платформу, другие — конкретную библиотеку, версию или задачу. Основная метрика проекта — средний по вопросам Recall@5. Она показывает, какую долю тегов каждого вопроса находит автотеггер.

## Inputs

Используются `Questions.csv` и `Tags.csv` из StackSample. Заголовок и текст объединяются с тегами по `Id`. При очистке HTML сохраняется содержимое блоков кода. Загрузка использует UTF‑8 с заменой недекодируемых байтов. [StackSample на Kaggle](https://www.kaggle.com/stackoverflow/stacksample/data)

Разбиение 80/10/10 хронологическое после удаления точных дублей нормализованного текста. В запуске использованы 20 000 вопросов для train и по 2 500 для validation и test. Тестовые вопросы опубликованы с 25 апреля по 19 октября 2016 года. Из 8 207 тегов в train порог в три вопроса оставил 2 626 тегов для моделей. В результатах учитываются все исходные теги test, в том числе отсутствующие в словаре.

## Checks performed

У всех моделей одни и те же тестовые вопросы и допустимые теги. Словарь заморожен перед обучением. DistilBERT выбирает эпоху по Recall@5 на validation. Команда `compare` проверяет совпадение подготовленных данных и тестовых вопросов, затем оценивает разность Recall@5 парным бутстрэпом по вопросам.

В отчёте HitRate@k — доля вопросов хотя бы с одним совпадением в первых k тегах. Precision@k делит число совпадений на k. Recall@k делит его на число истинных тегов вопроса. Micro‑F1 и Macro‑F1 вычисляются по предсказанным пятёркам.

## Findings

| Модель | HitRate@1 | HitRate@5 | Precision@5 | Recall@5 | Micro‑F1@5 |
|---|---:|---:|---:|---:|---:|
| Популярные теги | 7,80% | 38,16% | 8,15% | 14,80% | 10,20% |
| TF‑IDF + LinearSVC, только заголовок | 52,64% | 72,56% | 23,22% | 41,21% | 29,06% |
| TF‑IDF + LinearSVC, заголовок и текст | 66,20% | 84,44% | 30,19% | 52,66% | 37,77% |
| DistilBERT, заголовок и текст | 53,24% | 74,48% | 21,95% | 38,80% | 27,46% |

Добавление текста вопроса к заголовку повысило Recall@5 линейной модели на 11,45 п. п. Разность Recall@5 между DistilBERT и LinearSVC составила −13,86 п. п. Парный 95% бутстрэп‑интервал по 2 500 вопросам составил [−15,02; −12,72] п. п.

| Частота тега в train | Назначений на test | Покрытие словарём | Recall@5 LinearSVC | Recall@5 DistilBERT |
|---|---:|---:|---:|---:|
| 0 | 820 | 0% | 0% | 0% |
| 1–9 | 1 488 | 57,80% | 6,79% | 0% |
| 10–99 | 2 133 | 100% | 53,73% | 16,55% |
| 100 и более | 3 041 | 100% | 83,10% | 78,63% |

В вопросе `36849030` с истинным тегом `parsley.js` обе модели вернули более общие `javascript` и `jquery`. В вопросе `36911460` про Unity DistilBERT вернул `c#`, а LinearSVC не нашёл ни одного из двух тегов. Всего DistilBERT нашёл хотя бы один правильный тег на 71 вопросе, где LinearSVC не нашёл ни одного.

Связи из `tag_associations.json` помогают исследовать иерархию. Например, `java` встречался в 111 из 115 обучающих вопросов с тегом `swing` (confidence 96,5%, lift 10,25). Это наблюдение о совместной встречаемости.

## Decision

Для локального автотеггера выбрал LinearSVC по Recall@5. DistilBERT обучался четыре эпохи на RTX 4060 с лимитом в 128 токенов. Парный интервал отражает разброс по тестовым вопросам одного запуска. Для оценки вариативности обучения нужны повторные запуски с разными seed.

На одном CPU медиана обработки отдельного вопроса составила 1,3 мс у LinearSVC и 73,6 мс у DistilBERT. Замер сделан на 40 тестовых вопросах после прогрева и включает подготовку текста и ранжирование. Веса уже были загружены в память. Размер артефактов моделей составил 169 и 264 МиБ соответственно.

## Risks

- StackSample отражает исторический срез Stack Overflow. Словарь современного вопроса может отличаться.
- Проверка точных дублей не выявляет перефразированные вопросы.
- Форматирование кода упрощается при нормализации, а Transformer усекает длинные вопросы до заданного лимита токенов.
- Баллы CLI — отступы LinearSVC или логиты BERT. Они ранжируют теги внутри одного запроса и не калиброваны как вероятности.

## Next actions

Команды рассчитаны на запуск из корня проекта в PowerShell или bash. Для линейной модели достаточно `requirements.txt`. Для обучения Transformer на GPU нужна сборка PyTorch с CUDA.

```powershell
python -m pip install -r requirements.txt
python download.py
python -m stacktags prepare --out data/stacksample25k --max-questions 25000 --min-tag-count 3

python -m stacktags train prior --data data/stacksample25k --out artifacts/stacksample25k/popularity
python -m stacktags train linear --data data/stacksample25k --out artifacts/stacksample25k/linear --max-features 12000 --jobs 6
python -m stacktags train linear --data data/stacksample25k --out artifacts/stacksample25k/title-only --text-fields title --max-features 12000 --jobs 6
python -m stacktags compare --baseline artifacts/stacksample25k/title-only --candidate artifacts/stacksample25k/linear --out artifacts/stacksample25k/title-vs-full.json
```

```powershell
python -m pip install -r requirements-bert.txt
python -m stacktags train bert --data data/stacksample25k --out artifacts/stacksample25k/distilbert --revision 12040accade4e8a0f71eabdb258fecc2e7e948be --epochs 4 --batch-size 32 --max-length 128
python -m stacktags compare --baseline artifacts/stacksample25k/linear --candidate artifacts/stacksample25k/distilbert --out artifacts/stacksample25k/linear-vs-distilbert.json
```

Для полного BERT передайте `--checkpoint google-bert/bert-base-uncased` и уберите DistilBERT-специфичный `--revision`. Для более широкой выборки увеличьте `--max-questions` у `prepare`. Значение `0` использует все вопросы. При увеличении выборки и словаря растут требования к RAM, времени и диску. [Карточка весов DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased/tree/12040accade4e8a0f71eabdb258fecc2e7e948be)

Команда запускает локальный автотеггер для нового вопроса.

```powershell
python -m stacktags predict --run artifacts/stacksample25k/linear --title "How do I merge two pandas DataFrames by index?" --body "The indexes partially overlap. I want to keep all index values from both DataFrames." --top-k 5
```

Можно передать текст из файла через `--body-file question.txt` и переключить модель через `--run artifacts/stacksample25k/distilbert`. Для нового запуска укажите свободный путь `--out`.

## Artifacts

| Файл | Содержимое |
|---|---|
| [notebooks/stack_overflow_tags.ipynb](notebooks/stack_overflow_tags.ipynb) | Отчёт и запуск эксперимента в Jupyter |
| [reports/stacksample25k.json](reports/stacksample25k.json) | Агрегированные метрики, параметры и контрольные суммы сплитов |
| `data/stacksample25k/manifest.json` | Состав, даты и SHA‑256 сплитов, словарь и частоты тегов |
| `data/stacksample25k/tag_associations.json` | Направленные ассоциации тегов из train |
| `artifacts/stacksample25k/<model>/metrics.json` | Метрики, разобранные ошибки и параметры запуска |
| `artifacts/stacksample25k/<model>/predictions.jsonl` | ID, истинные теги и предсказания по каждому тестовому вопросу |
| `artifacts/stacksample25k/linear-vs-distilbert.json` | Парное сравнение Recall@5 |
| `artifacts/stacksample25k/title-vs-full.json` | Вклад текста вопроса в Recall@5 LinearSVC |
| `artifacts/stacksample25k/cpu-latency.json` | Замеры обработки одного вопроса обеими моделями |

Датасет и обученные веса исключены из Git через `.gitignore`. Тексты вопросов для разбора ошибок доступны в локальном `data/stacksample25k/test.jsonl` по ID. При публикации примеров из StackSample учитывайте атрибуцию и условия лицензии, указанные на странице датасета. [StackSample на Kaggle](https://www.kaggle.com/stackoverflow/stacksample/data)
