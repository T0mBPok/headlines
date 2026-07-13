# DocumentRenamer

OCR-помощник для распознавания заголовков страниц и копирования файлов с понятными именами.

## Быстрый запуск

1. Положи изображения в папку `pages/`.
2. Запусти:

```bash
./run.sh
```

3. Открой `http://127.0.0.1:8787`, проверь названия и нажми экспорт.
4. Готовые копии появятся в `output/`.

## Командный режим

Предпросмотр без переименования:

```bash
python -m document_renamer process-folder pages --dictionary data/titles.csv --dry-run
```

Реальное переименование файлов в `pages/`:

```bash
python -m document_renamer process-folder pages --dictionary data/titles.csv
```

## GPU

Для CUDA 13:

```bash
source .venv/bin/activate
pip install -r requirements-cuda13.txt
export DOCUMENT_RENAMER_RAPIDOCR_USE_CUDA=1
./run.sh
```
