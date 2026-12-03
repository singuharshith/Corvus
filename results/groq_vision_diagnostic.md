# Groq vision diagnosis

## Transport and model access

- The failed `urllib` request used `qwen/qwen3.8-27b` and returned HTTP 403 with the plain body
  `error code: 1010`. It contained no terms, permission, or organization-setting instructions.
- The same key successfully listed models through Groq's Python SDK (`GET /openai/v1/models`);
  the model inventory was:
  `allam-2-7b`, `canopylabs/orpheus-arabic-saudi`, `canopylabs/orpheus-v1-english`,
  `meta-llama/llama-prompt-guard-2-22m`, `meta-llama/llama-prompt-guard-2-86m`,
  `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b`,
  `qwen/qwen3.8-27b`, `whisper-large-v3`, and `whisper-large-v3-turbo`.
- Groq's [vision documentation](https://console.groq.com/docs/vision) lists
  `qwen/qwen3.8-27b` and `meta-models/muse-spark-open` as vision models. Only Qwen was in this
  key's model inventory; Muse Spark was not attempted because it was not listed.
- A 1x1 Qwen image probe returned HTTP 400: images must be at least 32 pixels in each dimension.
  A 32x32 image returned valid JSON. The CLI's corrected one-call vision check also passed with
  `qwen/qwen3.8-27b`.

The observed 403 was caused by the default urllib client signature: the endpoint returned the
plain edge body `error code: 1010`. Adding the descriptive `Corvus/0.1` User-Agent returned HTTP
200 from the model-list endpoint and allowed the vision check to pass. The check image was also
increased from 1x1 to 32x32. No console terms/permissions change was indicated, so no console
setting was changed.

## Rendered-frame VLM quota stop

The original real VLM evaluation used `qwen/qwen3.8-27b`: 60 frames were selected, 23 processed,
22 returned valid JSON, and 3 were cache hits. The next request failed with
`rate_limit_exceeded`: 200,000 tokens/day limit, 199,943 used, 2,332 requested; the response
suggested retrying in 16m22.8s. The response also linked to
<https://console.groq.com/settings/billing> for the Dev Tier upgrade option.

The later `python -m app.cli groq check` passed after a 17-second provider wait with two API
attempts. It estimated 4,300 tokens consumed and measured 486.6 ms on the successful call; the wait
is reported separately. The configured per-run guard is 15 API attempts and 40,000 estimated
tokens, with 2,048 tokens/image plus estimated prompt tokens. Rate-limit retries wait for the full
provider delay, and successful frames remain resumable through the hash cache.

The cached-only rescore used only the 22 valid cached captions, made zero API calls, and confirmed
object recall 0; captions mostly described schematic floor plans and drone markers. No local
fallback was added because the Groq model is listed for this key and successfully processed
rendered frames. Strict-real park-clip results are recorded in the live state and project report.
