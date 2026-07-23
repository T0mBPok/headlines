Local OCR models are optional.

By default the project lets `RapidOCR` auto-download supported models into this `models/` directory.

Installation:

- Base notebook environment: `pip install -r requirements.txt`
  This installs CPU `onnxruntime`.
- CUDA 13 notebook environment: `pip install -r requirements-cuda13.txt`
  This installs `onnxruntime-gpu` from the CUDA 13 nightly feed instead of the CPU package.
- To force GPU at runtime set `DOCUMENT_RENAMER_RAPIDOCR_USE_CUDA=1`

Russian OCR behavior:

- Detection prefers local `PP-OCRv6` and supports both:
  `models/PP-OCRv6_*_det_onnx/inference.onnx`
  and `models/PP-OCRv6_medium_det_onnx/PP-OCRv6_det_medium.onnx`
- Classification uses a local model if present, including:
  `models/PP-LCNet_x0_25_textline_ori_onnx/inference.onnx`
  or `models/ch_ppocr_mobile_v2.0_cls_mobile.onnx`
- Recognition for Russian prefers `PP-OCRv5 eslav` and otherwise falls back to `PP-OCRv5 cyrillic` automatically.
- Whole-document orientation uses `PP-LCNet_x1_0_doc_ori` when this file is present:
  `models/PP-LCNet_x1_0_doc_ori_onnx/inference.onnx`.
  The model classifies 0°, 90°, 180°, or 270° on a 224×224 preview before the single full OCR pass.
- Matching additionally applies a very conservative visual-confusable normalization based on Unicode data before title matching.
- If you have your own custom Russian `PP-OCRv6` recognition model, place:
  `models/PP-OCRv6_medium_rec_onnx/inference.onnx`
  and one of:
  `dict.txt`, `keys.txt`, or `ppocr_keys_v1.txt`

Environment overrides:

- `DOCUMENT_RENAMER_RAPIDOCR_DET_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_CLS_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_REC_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_REC_KEYS`
- `DOCUMENT_RENAMER_RAPIDOCR_RU_REC_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_RU_REC_KEYS`
- `DOCUMENT_RENAMER_RAPIDOCR_ESLAV_REC_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_ESLAV_REC_KEYS`
- `DOCUMENT_RENAMER_RAPIDOCR_CYRILLIC_REC_MODEL`
- `DOCUMENT_RENAMER_RAPIDOCR_CYRILLIC_REC_KEYS`
- `DOCUMENT_RENAMER_RAPIDOCR_USE_CUDA=1`
