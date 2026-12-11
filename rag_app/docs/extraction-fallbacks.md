# Extraction fallback controls

The extraction service keeps recovery behavior explicit so benchmark results are not silently changed. These settings are read by the backend process; restart the backend after changing them.

## Answer-changing repairs

Both repair paths are enabled by default. They can be disabled for strict benchmark runs so a failure is reported instead of making another model call that could change the answer.

| Environment variable | Default | Enable only when | Effect |
| --- | --- | --- | --- |
| `EXTRACTION_ALLOW_FORMATTING_REPAIR` | `true` | Normal application and recovery-enabled benchmark runs | Allows one Cohere call to re-emit malformed JSON |
| `EXTRACTION_ALLOW_SCHEMA_REPAIR` | `true` | Normal application and recovery-enabled benchmark runs | Allows one Cohere call to rewrite data to satisfy the schema |

Explicitly enable both repairs:

```text
EXTRACTION_ALLOW_FORMATTING_REPAIR=true
EXTRACTION_ALLOW_SCHEMA_REPAIR=true
```

Because both default to `true`, strict benchmark runs must set them explicitly to `false`.

## Format fallback

There is no TOON-to-JSON fallback. If TOON encoding fails, a TOON request fails and is not counted as a valid TOON run. JSON must be requested explicitly.

## Retry controls

```text
EXTRACTION_BATCH_ATTEMPTS=1       # strict first-response benchmark
EXTRACTION_BATCH_CONCURRENCY=1    # deterministic benchmark order
```

`EXTRACTION_BATCH_ATTEMPTS` defaults to `2`. A retry can produce a different model response, so use `1` when measuring unrepaired first-response behavior. Parser HTTP retries and retrying failed/empty Cohere pages are intentionally scoped to transient transport failures; successful pages are not re-submitted.

## Batching controls

```text
EXTRACTION_INPUT_TOKEN_BUDGET=12000
EXTRACTION_MAX_PAGES_PER_BATCH=4
```

These control context size, not answer repair. Changing them can change recall, duplicate records, and latency, so keep them identical across parser comparisons.

## Schema compilation

```text
EXTRACTION_COHERE_SCHEMA_COMPACT_THRESHOLD_BYTES=131072
```

Schemas larger than this threshold use compact JSON mode and are still validated locally. This is a provider compatibility fallback, not a data-repair call.

## Per-request controls

The extraction API supports `force_reparse: true` to bypass parser cache. Use it when comparing fresh parser output, and use the same setting for every pipeline in a comparison.

## Recommended strict benchmark configuration

```text
EXTRACTION_ALLOW_FORMATTING_REPAIR=false
EXTRACTION_ALLOW_SCHEMA_REPAIR=false
EXTRACTION_BATCH_ATTEMPTS=1
EXTRACTION_BATCH_CONCURRENCY=1
```

Do not commit credentials or a `.env` file. These settings may be supplied temporarily in the shell or in the local untracked `.env` file.
