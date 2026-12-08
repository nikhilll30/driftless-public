# FLUX 3 Image Klein API notes

Verified 2026-10-25 against BFL's documentation (docs.bfl.ai redirects to
its canonical docs.bfl.ml pages). No generation requests were made.

## Transport and requests

- Base URL: `https://api.bfl.ai`; authenticate using `x-key: BFL_API_KEY`.
  Send JSON with `Content-Type: application/json`.
- Text-to-image and editing both use `POST /v1/flux-3-image-klein`.
- Required `prompt`: free-form text. For editing, `images` accepts one image
  string or an array of 1–10 HTTP(S) URLs **or base64 strings**. The first is
  the source image. Driftless sends base64 PNG, so it does not upload to S3.
- `aspect_ratio`: `auto` preserves the first reference's shape; text-to-image
  defaults to a square. A ratio such as `4:3` can override it.
- `resolution`: `768sq`, `1k`, `1.5k`, `2k`, `4k` (equal-area tiers, not a
  guarantee that both sides equal the tier name). Our interface accepts these
  case-insensitively, including the stub's `1K` default.
- Alternatively `width` and `height`, both 64–6256 pixels, set exact size and
  override resolution and aspect ratio. Maximum area: 16,822,272 pixels.
  Edits request the source's exact width/height and reject out-of-range sources.
  The tier remains internal for fallback cost lookup. Generation at 1K now
  requests exact 1024x1024 dimensions for reproducible datasets; other tiers
  still use the resolution field.
- `seed`: optional unsigned 32-bit integer (0–4294967295).
- `output_format`: `jpeg` (default) or `png`; we request PNG to avoid lossy
  output when assessing pixel preservation. `steps`: optional 1–16 (default 16).
- `safety_tolerance` defaults to 2. The endpoint schema says 0–7 with
  organization-specific approved maxima; the general errors guide currently
  gives a narrower FLUX 3 range. We leave the default unchanged.
- API usage examples submit ordinary prompts. BFL warns that **local** Klein
  inference must run its separate prompt upsampler; this client uses the hosted
  endpoint and does not download or invoke the upsampler locally.

Sources: [Klein endpoint/schema](https://docs.bfl.ai/api-reference/utility/generate-an-image-with-flux-3-klein),
[Klein guide](https://docs.bfl.ai/flux_3/flux3_image_klein).

## Bounding boxes

Native layout guidance exists, but there is **no separate bbox/mask field** in
this endpoint. Append a JSON element table to the instruction in `prompt`.
Our half-open pixel box `(x0, y0, x1, y1)` maps to BFL's integer
`[top, left, bottom, right]`, normalized to 0–1000:

```python
[round(y0 / height * 1000), round(x0 / width * 1000),
 round(y1 / height * 1000), round(x1 / width * 1000)]
```

For replacement/recoloring we append a row with `id: "edit_region"`,
`from: null`, `src_bbox: null`, `tgt_bbox: mapped_box`, and `desc: instruction`.
The prompt references `<ref_image_0>` and `<edit_region>` and asks to preserve
all other areas. Keep/move rows instead reference `from: "ref_image_0"` and
supply source and target boxes; generation rows use `bbox`.

**Boxes guide placement; they are not clipping masks.** The client returns the
exact downloaded model bytes, without decoding, resizing, or compositing. This
allows Suite A to measure native preservation. Optional `composite_region` in
`composite.py` copies the edited rectangle onto the source RGB grid and writes
PNG; Part 2's agent decides when to use it. It requires matching dimensions
and can introduce seams. Composite preservation is not evidence of raw BFL
performance. Coordinates refer to the decoded pixel grid.

Source: [Bounding boxes and coordinate conversion](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes).

## Submission, polling, and errors

Submission returns `{"id": "...", "polling_url": "https://...", "cost": 0.9,
"input_mp": 1.0, "output_mp": 1.0}`; only `id` and `polling_url` are required.
`cost` is in **credits**, where one credit is $0.01 USD.

Always poll the returned `polling_url`, including its region and query string;
do not rebuild it from the global endpoint. The client authenticates only HTTPS
polling URLs under `bfl.ai`, keeping keys out of CDN downloads. Poll responses
contain `id`, `status`, `result`, optional `progress`, `details`, and `preview`.
For `Ready`, read `result.sample` (a signed image URL) and download it immediately.
Only `Ready` succeeds. `Pending`, `Reasoning`, `Generating`, and all other
unknown statuses keep polling until the deadline. `Error`, `Failed`, `Request Moderated`,
`Content Moderated`, and `Task not found` are terminal. Moderation can return
`result: null` with `details["Moderation Reasons"]`.

HTTP errors: 400 malformed request; 402 insufficient credits; 403 unauthorized
resource/key; 422 invalid parameters; 429 rate limit; 500 server error;
503 temporarily unavailable. POST retries only 429 and connection-establishment
errors, never 5xx or read timeouts (the task might already be billable).
GET polling/download also retry 5xx. Each operation allows three total attempts
with exponential 1s, 2s delays. Poll retries never resubmit generation.

Each HTTP attempt has a 60s timeout (bounded by remaining polling time).
Polling waits 2s per iteration, with a 180s total deadline including retry
backoff; no more polls start after the deadline. Already received Ready or failure
responses are handled before the deadline check; a Ready response at the
deadline is retained and downloaded. An accepted task may still
finish and be billed after a local timeout. Download has its own 60s timeout.

Each invocation that reaches submission appends a record to `logs/costs.jsonl`
(configurable using `COST_LOG_PATH`, resolved to an absolute path once when
settings load) with UTC `ts`, `endpoint`, `model`, `resolution`, `cost_usd`, `cost_source`,
`latency_s`, `request_id`, and last `status`, including accepted tasks whose
polling or download later fails. A submission failure without a task ID has
unknown/null cost (not zero). Never log keys, prompts, or reference images.

Sources: [Integration guide](https://docs.bfl.ai/api_integration/integration_guidelines),
[Errors](https://docs.bfl.ai/api_integration/errors),
[Endpoint response schema](https://docs.bfl.ai/api-reference/utility/generate-an-image-with-flux-3-klein).

## Pricing snapshot

The Markdown pricing tables have blank cells because the documentation uses a
client-side `Pricing` component. We inspected that component in the official
pricing page and fetched the same **published, public Sanity pricing data** it
uses. Prices below are USD per image; editing and text-to-image cost the same.

| Resolution | Credits | USD |
| --- | ---: | ---: |
| 768 × 768 (`768sq`) | 0.8 | 0.008 |
| 1K | 0.9 | 0.009 |
| 1.5K | 1.1 | 0.011 |
| 2K | 1.4 | 0.014 |
| 4K | 3.6 | 0.036 |

The client prefers the submission's actual `cost` converted from credits to
USD (`cost_source: api`). If omitted, it uses this dated tier estimate
(`cost_source: published_estimate`), which may become stale. Updating estimates
requires rechecking the published table; the API-reported cost remains authoritative.

Sources: [Official pricing](https://docs.bfl.ai/quick_start/pricing#flux-3-image-klein),
[published pricing backing that page](https://2gpum2i6.api.sanity.io/v2025-02-19/data/query/production?perspective=published&query=%2A%5B_type%20%3D%3D%20%22pricing%22%5D%5B0%5D%7BpricingCards%5B%5D%7BapiEndpoint%2CimageTierRates%7D%7D).

## Drift metrics and offline testing

DINOv2-small uses the CLS token and cosine similarity of the complete images,
clipped to [0, 1]. LPIPS uses AlexNet on RGB tensors in [-1, 1]. SSIM uses
8-bit RGB with data_range 255. Outside metrics zero the bbox in both images,
then resize to a common size with longest side <=1024 and mask again to avoid
resampling leakage. LPIPS uses spatial=True; SSIM uses full=True. Each spatial map is averaged
only over outside pixels (nearest-neighbor mask resizing for LPIPS). A full-image
bbox has no outside pixels, so both outside metric scores are None. Outside fields are None when no bbox is supplied.
Pixel identity is checked on the original aligned RGB grid, before downsampling,
so tiny differences are not silently lost. Size mismatch cannot be pixel-identical.

Models are loaded lazily once per process, put in eval mode on CPU, and run under
inference mode. The first production scoring call needs cached weights or access
to Hugging Face / PyTorch model downloads. Unit tests inject deterministic model
stand-ins; they exercise real masking, resizing, SSIM, cosine calculation and
aggregation but do not validate pretrained model accuracy. Tests forbid socket
connections and DNS resolution. No BFL, Anthropic, S3, or model-weight downloads
are made by tests.
