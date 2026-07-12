# Flutter client contract (japan_ebook2)

This server's only real consumer is the Mekuru Flutter app at `C:\Users\matth\Projects\japan_ebook2`.

## Client files
- `lib/features/manga/data/services/manga_ocr_client.dart` — POST /ocr client. Multipart fields: `image` (file, mime sniffed from filename+16 bytes, defaults image/jpeg), `job_id` + `page_index` (strings, only sent together, and only for the built-in server). Auth: `Authorization: Bearer <token>`. Retries 3x with exponential backoff; non-retriable statuses: 401/402/403/404/409/422; honors Retry-After on 429; per-attempt timeout default 90s (raised from 30s in 2026-07 to survive Modal cold starts). Parses `detail` as either string or `{code, message}` into `OcrServerException(statusCode, message, code, retryAfter)`.
- `lib/features/settings/data/services/ocr_server_health_client.dart` — GET /health, 5s timeout, requires `status == "ok"` (lowercased). Extra response fields (e.g. `models_loaded`) are ignored — safe to add fields, never rename `status`.
- `lib/features/manga/data/models/mokuro_models.dart` `MokuroTextBlock.fromOcrJson` — parses `box`, `vertical`, `font_size`, `lines_coords`, `lines` (snake_case). OcrPageResponse field names here are a wire contract; do not rename.
- `ocr_server_config.dart` hardcodes the built-in server URL `https://mostrowski123--mekuru-ocr-fastapi-app.modal.run`.

## Billing flow
`job_id` is minted by a SEPARATE Firebase Cloud Functions billing API (`functions/src/index.ts` in japan_ebook2, routes `/ocr/jobs`, `/ocr/jobs/{id}/finalize`), which writes the `ocr_jobs` Firestore collection that this server's `BillingService` reads. The built-in-server + credits path is implemented end-to-end but NOT wired into the app UI yet (as of 2026-07); the UI only drives the custom-server (shared AUTH_API_KEY) path.

## Deliberate decisions (2026-07)
- BILLING_ENFORCED stays off on the Modal deployment: personal use for now (owner's words). Revisit before hosting for others — see README "Hosting for other people".
- The hand-rolled `email.parser` multipart parsing in `app/routers/ocr.py` is intentional and was empirically verified to round-trip arbitrary binary losslessly (all-256-bytes, CRLF-heavy, header-lookalike payloads). Don't swap it for python-multipart without reason.
- The per-request `Image.MAX_IMAGE_PIXELS = settings.max_image_pixels` reassignment in ocr.py looks redundant but is required: tests mutate the setting at runtime.
- Pins in `modal_app.py` duplicate `requirements.txt`; dependabot only updates the latter — keep in sync manually.
