# @propio-ai/providers

Provider adapters for LLM APIs with a unified streaming chat interface. Supports Anthropic (Claude), Ollama, OpenRouter, OpenAI, Meta Model API, Google Gemini, xAI (Grok), and Cloudflare Workers AI.

Extracted from [propio-agent](https://github.com/esack7/propio-agent), which uses it as its provider layer.

## Bedrock removal and migration

Bedrock support and the AWS SDK runtime dependency have been removed. Existing
`type: "bedrock"` entries fail with an actionable error before provider construction
or network requests, including when they are not the default. Remove the entry
and update the default selection, or explicitly configure a supported provider
such as Anthropic with its own credentials and model IDs. There is no automatic
credential, model or billing fallback. AWS access was declined and no Bedrock live
validation passed. Historical receipts remain pinned to their original commits.
Future reintroduction from Git history requires a separately scoped provider spec
and live acceptance. This change does not alter private configuration or AWS resources.

## Install

```bash
npm install @propio-ai/providers
```

Requires Node.js >= 20. ESM only.

## Usage

```ts
import { createProvider, type ChatStreamEvent } from "@propio-ai/providers";

const provider = createProvider({
  name: "claude",
  type: "anthropic",
  models: [
    {
      name: "Claude Sonnet",
      key: "claude-sonnet-4-6",
      contextWindowTokens: 200000,
    },
  ],
  defaultModel: "claude-sonnet-4-6",
  apiKey: process.env.ANTHROPIC_API_KEY,
});

for await (const event of provider.streamChat({
  model: "claude-sonnet-4-6",
  messages: [{ role: "user", content: "Hello!" }],
})) {
  if ("type" in event && event.type === "assistant_text") {
    process.stdout.write(event.delta);
  }
}
```

### OpenAI

The first-party OpenAI provider uses the Responses API. Supply an API key directly or set `OPENAI_API_KEY`:

```ts
import { createProvider } from "@propio-ai/providers";

const openai = createProvider({
  name: "openai",
  type: "openai",
  models: [
    {
      name: "GPT-5.5",
      key: "gpt-5.5",
      contextWindowTokens: 1_050_000,
    },
    {
      name: "GPT-5.4",
      key: "gpt-5.4",
      contextWindowTokens: 1_050_000,
    },
    {
      name: "GPT-5.4 mini",
      key: "gpt-5.4-mini",
      contextWindowTokens: 400_000,
    },
  ],
  defaultModel: "gpt-5.5",
  apiKey: process.env.OPENAI_API_KEY,
});
```

Model support is configuration-driven. To adopt a newly generally available model, add its model ID, display name, and documented context window to `models`, then optionally select it as `defaultModel`. The provider does not contain a model-name allowlist or version-specific routing. Check [OpenAI's model catalog](https://developers.openai.com/api/docs/models) for current IDs and limits before changing configuration.

The provider streams assistant text, function calls, and OpenAI-provided reasoning summaries through the shared event contract. Tool-call continuation preserves encrypted OpenAI reasoning state internally; raw chain-of-thought is never exposed as an event.

### Meta Model API

The Meta provider uses Meta's OpenAI-compatible Responses API. Supply an API key directly or set `META_API_KEY`:

```ts
import { createProvider } from "@propio-ai/providers";

const meta = createProvider({
  name: "meta",
  type: "meta",
  models: [
    {
      name: "Muse Spark 1.1",
      key: "muse-spark-1.1",
      contextWindowTokens: 1_048_576,
    },
  ],
  defaultModel: "muse-spark-1.1",
  apiKey: process.env.META_API_KEY,
});
```

Meta requests stream from `https://api.meta.ai/v1/responses` without server-side response storage. Encrypted reasoning and completed output items are preserved internally so tool-call turns can be replayed in provider order. Model support remains configuration-driven; future Meta model IDs do not require a library update.

When reasoning is requested, explicit Meta reasoning summaries are emitted as
`reasoning_summary` events and Meta `commentary` message text is emitted as
`thinking_delta` events. Final answer text remains `assistant_text`. Opaque
encrypted reasoning is retained only for continuation and is never emitted as
visible output.

The provider reads only the namespaced `META_API_KEY` environment variable; it does not fall back to the generic `MODEL_API_KEY`. Meta continuation state can include completed assistant commentary items, so `reasoningContent` may contain plaintext user-visible commentary in addition to opaque reasoning and function-call state. Applications that persist `reasoningContent` should protect it as conversation content.

## API

### Factory

- `createProvider(config, modelKey?, onDiagnosticEvent?, debugLoggingEnabled?, retryConfig?, runtimeOptions?)` — instantiate an `LLMProvider` from a `ProviderConfig`
- `extractModelFromConfig(config)` — read the default model key from a provider config

### Provider contract

`LLMProvider` exposes `name`, `getCapabilities()`, and `streamChat(request)`, which yields `ChatStreamEvent` values (`assistant_text`, `thinking_delta`, `tool_calls`, `status`, `reasoning_summary`, `terminal`).

`ProviderCapabilities.supportsSyntheticToolCallHistory` is `false` for providers (currently Gemini) that reject caller-fabricated assistant tool-call history; callers should inline such content into a user message instead.

### Model capabilities and request controls

`getCapabilities(modelKey?)` describes the selected model and adapter transport in
`features`, independently reporting tools, parallel calls, exposed reasoning,
structured output, caching mechanisms/controls/counters, and usage. Capability
values are `supported`, `unsupported`, or `unknown`. Missing legacy `features` and
`unknown` mean consumers should send an ordinary prompt without optional feature
controls; they do not mean a reported zero or verified support. Usage support
means the adapter can observe counters when returned, not that every stream
reports them. Cache descriptions are conservative for models outside the native checkpoint allowlist.

Model entries may optionally declare `capabilities` for `toolCalling`,
`parallelToolCalls`, `exposedReasoning`, and `structuredOutput`, using those same
three values. These are caller-maintained assertions for the exact configured
model and transport, not live discovery. Unknown/fallback model keys never inherit
another model's declarations. Existing model lists require no changes.

`ChatRequest.toolChoice` accepts `auto`, `none`, `required`, or `{ name: "lookup" }`.
Named choices must reference a tool in `request.tools`. `maxOutputTokens` accepts a
positive safe integer. Omission preserves each adapter's defaults. These map to
native Messages, Responses, Chat Completions, and Ollama output controls.
OpenAI-style requests omit tool choice when no tools are sent, including
OpenRouter retries that remove tools. Ollama has no explicit tool-choice control; ChatGPT plan access rejects both
explicit tool choice and output limits pending transport verification. Anthropic
forced choices cannot be combined with thinking, and manual thinking output
limits must exceed its thinking budget. OpenRouter never removes tools when a
required or named choice was requested.

`providerOptions` is a discriminated, allowlisted extension, for example
`{ provider: "ollama", keepAlive: 300 }` (seconds of model residency, not a cache
checkpoint) or `{ provider: "anthropic", temperature: 0.5 }`. Other API adapters
accept their own discriminator and `temperature` (0–1 for Anthropic,
0–2 otherwise), subject to model restrictions. Original GPT-5 and o1/o3/o4 reasoning models and
Anthropic thinking reject temperature; model names outside those documented
restrictions retain normal temperature forwarding. ChatGPT plan access rejects extensions.
Invalid values, cross-provider options and unknown fields fail before submission.
No extension can override roles, models, endpoints, authentication or whole bodies.
These controls have credential-free fixture coverage; live model acceptance is
not claimed by this slice.

### Native cache checkpoints

`ChatRequest.cacheCheckpoint = { systemMessageIndex: 0, ttl: "5m" }` marks the
last stable system message (index among system messages). Put runtime facts in
later system messages; all instructions remain visible. Legacy consumers still
receive ordinary text messages. Omission preserves uncached request defaults.
Empty non-boundary system blocks are omitted; checkpoint indices still refer to the original system-message list.
Anthropic sends block-level ephemeral `cache_control`. Tools precede system content in the cached prefix;
changing tools or earlier instructions invalidates reuse. This does not enable
top-level automatic placement, which would move with conversation history.

Eligibility is deliberately bounded to the model IDs in the adapter capability
resolver. Unknown models reject explicit checkpoints before I/O. Listed Claude models support five-minute and one-hour TTLs.
The single checkpoint stays below the four-checkpoint limit. Minimum prefix
lengths vary by model (typically 1,024–4,096 tokens); shorter requests may succeed
without caching.
Native read/write counters retain missing, zero and positive values in tracing;
cache categories must not be added to provider totals. Fixture coverage is
experimental evidence; live acceptance remains pending. See the
[Anthropic caching guide](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

### Responses prompt caching

OpenAI API and Meta cache controls use `providerOptions`, for example
`{ provider: "openai", promptCacheKey: "opaque-session-id", promptCacheRetention: "24h" }`.
Keys must be nonempty and at most 64 characters. Retention is `in-memory` or
`24h` (the adapter sends `in_memory` for `in-memory`); extended retention requires a supported model and explicit selection.
The capability resolver describes documented Responses families; unknown model IDs
remain usable with ordinary defaults and reject explicit cache controls.
Extended retention follows the explicit model list in the
[OpenAI caching guide](https://developers.openai.com/api/docs/guides/prompt-caching),
including GPT-5, GPT-4.1 and GPT-5.1 Codex variants. Routing-key support is
resolved separately for recognized Responses families and their variants.
[Meta documents routing keys and Responses retention](https://dev.meta.ai/docs/prompt-caching).
OpenAI GPT-5.6 and later Responses models accept typed
`promptCacheOptions: { mode?: "implicit" | "explicit", ttl?: "30m" | "12h" }`.
A `cacheCheckpoint` sends `prompt_cache_options.mode: "explicit"` and an
`input_text` block with `prompt_cache_breakpoint: { mode: "explicit" }`;
system instructions retain developer authority. Empty non-boundary system blocks
are omitted without moving the selected boundary. Explicit mode requires a
checkpoint. Use provider options for lifetime, rather than checkpoint TTL.
Earlier models retain `promptCacheRetention`; GPT-5.5 and GPT-5.5 Pro accept only
`24h`. Generation-mismatched controls fail before submission. Reported
`input_tokens_details.cache_write_tokens` is retained independently of reads and
input totals. These mappings follow the
[OpenAI prompt-caching guide](https://developers.openai.com/api/docs/guides/prompt-caching);
fixture coverage is experimental and live acceptance remains pending.

ChatGPT plan access has independent capabilities: optional cache controls remain
unverified and are rejected. Stable developer instructions and completed-response
cached-input counters are preserved. Cache misses and continuation retain the
selected token source and transport; no API billing fallback is introduced. Subscription instances send a random opaque
`session-id` header, stable across requests and retries and isolated between
instances, following [Codex's Responses affinity handling](https://github.com/openai/codex/blob/main/codex-rs/core/src/client.rs).
Keep each instance scoped to its selected account; create a new instance when
switching accounts. The ID contains no account label or prompt content.
This mapping has fixture coverage; production live acceptance remains pending.
API and Meta fixtures cover configured credentials and endpoint across continuation.
Reported cached input retains missing, zero, and positive values; cache writes
remain unknown when no documented counter is returned. Cache counts overlap input
tokens and must not be added to totals. All paths remain experimental with
credential-free fixtures; live cache acceptance is pending.

### Routed prompt caching (experimental)

Gemini's OpenAI-compatible chat route accepts
`{ provider: "gemini", cachedContent: "cachedContents/resource" }` for recognized
Gemini 2.5/3 models. The caller owns the resource, its model match, expiration,
creation and deletion. Referenced resources own system instructions and tool
definitions: omit those from the request to prevent duplication. This includes
runtime-context system messages after a stable boundary; callers using a cache
reference must supply volatile context in user messages. User messages
and signed tool history remain on the ordinary compatibility path. Expired or
model-mismatched resources surface the upstream error; no uncached replay is
introduced.

OpenRouter accepts `{ provider: "openrouter", sessionId: "opaque-session" }`
for sticky routing. Configured routing constraints and `fallbackModels` remain
on the request. Capability resolution includes the requested model and deduplicated configured fallback candidates, intersecting cache support across candidates. Explicit checkpoints
require every candidate to use the same documented mechanism: Claude routes send
block-level `cache_control` for documented OpenRouter IDs such as
`anthropic/claude-sonnet-4.5` and `anthropic/claude-sonnet-4.6`. OpenAI Chat Completions breakpoint and mode spelling
through OpenRouter remains unverified, so OpenAI routes reject checkpoints and
checkpoint TTLs before I/O; omit the checkpoint on those routes. Claude routes
require explicit checkpoints and do not advertise automatic reuse. Unknown
candidates reject checkpoints before I/O.
Pinned non-native upstreams have unknown cache capabilities and reject explicit
checkpoints. Automatic reuse still depends on the upstream actually selected; a changed route
can miss the cache. Returned model and `upstreamProvider` metadata and reported cache counters describe
the observed response rather than guaranteeing a hit.

xAI accepts `{ provider: "xai", conversationId: "opaque-session" }`, sent as
`x-grok-conv-id` on both Chat Completions and Responses, including regional
endpoint retries. Reasoning requests select Responses; ordinary requests select
Chat Completions. Cloudflare accepts
`{ provider: "cloudflare", sessionAffinity: "opaque-session" }`, sent as
`x-session-affinity` on Workers AI chat completions. This is prefix reuse,
independent of AI Gateway response caching. Cache eligibility is limited to the three
model IDs recognized by the adapter capability resolver, based on the
[Workers AI prompt caching model list](https://developers.cloudflare.com/workers-ai/features/prompt-caching/). Affinity identifiers must contain no
private prompt material. Omission preserves existing routing defaults.

These routes preserve missing, zero and positive cached-input counters;
OpenRouter also retains reported `prompt_tokens_details.cache_write_tokens`.
Cache categories overlap input totals. Credential-free fixtures pin request
routes and controls; live cache hits and model/region eligibility remain pending.

### Configuration

- `validateProvidersConfig(value)` — validate an arbitrary parsed value as a `ProvidersConfig`
- `resolveProvider(config, name?)` / `resolveModelKey(provider, key?)`
- `getDefaultProviderModelSelection(config)` / `updateDefaultProviderModelSelection(config, providerName, modelKey?)`
- `loadProvidersConfig(filePath, options?)` / `loadProvidersConfigAsync(filePath, options?)` — load + validate from an explicit file path; `options.missingMessage` customizes the missing-file error
- `writeProvidersConfig(filePath, config)` — atomic write
- `updateDefaultProviderModelSelectionInFile(filePath, providerName, modelKey?)`

### Errors

`ProviderError` and subclasses `ProviderAuthenticationError`, `ProviderRateLimitError`, `ProviderCapacityError`, `ProviderModelNotFoundError`, `ProviderContextLengthError`, `ProviderInvalidRequestError`. A non-context-length HTTP 400 is reported as `ProviderInvalidRequestError` and is not retried by OpenAI-compatible providers or OpenRouter.

### Diagnostics

Pass a `ProviderDiagnosticListener` to `createProvider` to receive `ProviderDiagnosticEvent`s (currently `provider_retry`, emitted when a request is retried).

### Request tracing

`ChatRequest.trace` accepts caller-owned session, run, turn, request, and operation identities plus a request purpose. `ChatRequest.onTraceEvent` observes logical request and network-attempt lifecycle events without creating files or discovering application directories. Observer failures are isolated from provider behavior.

Providers created through the normal factory emit attempt start, connection, failure, and retry-wait records from the shared retry machinery. OpenRouter additionally records its final-retry tools-removal mutation. Wrap any `LLMProvider` with `withProviderTracing(provider)` to add logical request start/completion/failure records while preserving the streamed event contract. The wrapper is explicit so `createProvider` continues returning the concrete adapter type for compatibility.

Set `ChatRequest.captureRequestPayload` to `true` alongside `trace` and `onTraceEvent` to receive `provider_attempt_payload` for every adapter-level attempt. It contains the adapter's HTTP JSON body or SDK input object as a defensive snapshot, including prompts and tool definitions; it does not contain authentication headers. This is private data: callers must explicitly opt in and protect any persisted copy. SDKs may further transform their input or retry internally before sending it, so this is not a byte-for-byte wire capture or a guarantee of one event per network request. If payload capture fails, an `unavailable` event is emitted without interrupting the request. Standard tracing leaves this event disabled.

Attempt records include a stable attempt ID, attempt number, endpoint class, connection time, first-useful-output time, and terminal duration. Response metadata records the upstream request ID and actual routed model when the provider exposes them. xAI regional fallback requests are separate attempts rather than an opaque operation inside one retry.

Usage records keep input, output, cache-read, cache-write, reasoning, and total token counters distinct. Each report is marked as cumulative or delta and as reported, partial, or unavailable; missing values are never converted to zero. OpenRouter's provider-reported USD charge is retained separately when present. Reasoning tokens remain part of output tokens for providers that document them as an output-token breakdown.

| Adapter    | Trace availability                                                                                                         |
| ---------- | -------------------------------------------------------------------------------------------------------------------------- |
| Anthropic  | Message ID, actual model, cumulative input/output/cache/thinking usage, raw stop reason                                    |
| Ollama     | Actual model and final prompt/evaluation counts; no upstream request ID                                                    |
| OpenRouter | Response ID, routed model/upstream provider, cumulative usage and reported charge, raw stop reason, tools-removal mutation |
| OpenAI     | Responses ID/model, cumulative input/output/cache/reasoning usage, raw response status                                     |
| Meta       | Responses ID/model, cumulative input/output/cache/reasoning usage, raw response status                                     |
| Gemini     | OpenAI-compatible or native Gemini usage fields, response ID/model when supplied, raw finish reason                        |
| xAI        | Response ID/model and usage when supplied, raw finish reason/status, distinct global and regional endpoint attempts        |
| Cloudflare | OpenAI-compatible response ID/model and usage when supplied, raw finish reason                                             |

Adapter events are emitted only from fields actually returned by the installed SDK or wire response. When a traced logical request completes without any provider usage report, `withProviderTracing` emits one explicit `unavailable` usage record linked to the final attempt.

## Development

```bash
npm install
npm test              # unit tests
npm run test:integration  # live-API tests (needs provider credentials)
npm run build
```

## ChatGPT plan access

OpenAI API access remains the default when `auth` is absent or `{ mode: "api-key" }`. ChatGPT plan access is explicit and never reads an API environment key or falls back to API billing. The application owns browser sign-in, secure storage, renewal and account selection.

```ts
import {
  createProvider,
  OpenAiSubscriptionProvider,
} from "@propio-ai/providers";

// applicationCredentials is your application's immutable account registry.
const config = {
  type: "openai" as const,
  name: "openai-personal",
  auth: { mode: "chatgpt" as const, accountId: "your-registration-id" },
  defaultModel: "your-discovered-model",
  models: [
    {
      key: "your-discovered-model",
      name: "Selected model",
      contextWindowTokens: 128000,
    },
  ],
};
const provider = createProvider(
  config,
  undefined,
  undefined,
  false,
  undefined,
  {
    openAiSubscription: { idleTimeoutMs: 600000 }, // Optional: ten-minute idle bound.
    openAiCredentialSource: (accountId) => ({
      getAccessToken: (signal) =>
        applicationCredentials.getAccessToken(accountId, signal),
    }),
  },
);

// Or construct directly, with the same caller-owned renewable source.
const direct = new OpenAiSubscriptionProvider({
  model: config.defaultModel,
  contextWindowTokens: 128000, // User-selected prompt budget; not catalog capacity evidence.
  idleTimeoutMs: 600000, // Optional; the default is five minutes between chunks.
  getAccessToken: (signal) =>
    applicationCredentials.getAccessToken(config.auth.accountId, signal),
});
```

The source runs before each request attempt and must durably persist rotating credentials before returning a token. No API-key environment variable is read when this source is supplied. Do not serialize the source or tokens into provider configuration. Public Responses requests use developer instructions, full-history replay and local namespaced functions. Tools and terminal success require `response.completed`; failures, incomplete/EOF, malformed streams, abort and idle timeout stop tool admission. The five-minute idle timeout resets per chunk and can be adjusted through `idleTimeoutMs` directly or `runtimeOptions.openAiSubscription.idleTimeoutMs` in the factory (positive integer milliseconds up to 2147483647). It does not apply to existing API providers.

Text is supported; images and hosted tools are explicitly rejected pending verification. Safe plan-specific `ChatGptPlanError` metadata includes code/status/request ID. Generic HTTP authentication, missing-model, invalid-request and rate-limit failures retain their existing typed provider errors; context-length and invalid-subscriber codes are typed too. Generic HTTP 429 admission failures can retry within the caller's retry budget; plan usage limits and ambiguous transport failures do not replay. Usage included in a failed stream is traced without admitting tools or recording successful completion. Plan limits link to [Manage usage](https://chatgpt.com/settings/usage), and do not trigger billing changes.

## Adapter cache matrix

All rows are **experimental**: credential-free request/usage fixtures are evidence
of serialization only. No live model/account/region combination is verified here.
`adapterCacheMatrix.test.ts` constructs all nine modes through the public factory.
Unknown models remain usable; unknown capability values require ordinary defaults.

| Adapter / transport        | Selected model conditions                                     | Cache request controls                     | Usage visibility                                            | Status / evidence                           |
| -------------------------- | ------------------------------------------------------------- | ------------------------------------------ | ----------------------------------------------------------- | ------------------------------------------- |
| Anthropic Messages         | Bounded Claude IDs, including 5.5 and Opus 4.1                | Stable checkpoint, 5m/1h                   | Reported reads/writes                                       | Experimental; credential-free fixtures only |
| Ollama chat                | Server/model dependent prefix reuse                           | No cache control; keepAlive is residency   | prompt_eval_count is evaluation, cache reads/writes unknown | Experimental; credential-free fixtures only |
| OpenAI API Responses       | Recognized Responses families; generation restrictions above  | Key, retention or cache options/checkpoint | Reads; writes on explicit-capable generations when returned | Experimental; credential-free fixtures only |
| OpenAI ChatGPT Responses   | Selected account/model                                        | Optional controls unverified, rejected     | Returned reads; writes unknown                              | Experimental; credential-free fixtures only |
| Meta Responses             | Recognized Muse models                                        | Key, retention                             | Returned reads; writes unknown                              | Experimental; credential-free fixtures only |
| Gemini compatibility chat  | Gemini 2.5/3                                                  | Caller-owned cachedContent reference       | Native or compatibility reads; writes unknown               | Experimental; credential-free fixtures only |
| OpenRouter chat            | Intersection of model/fallback candidates; upstream dependent | sessionId; eligible Claude checkpoints     | Returned reads/writes and observed upstream                 | Experimental; credential-free fixtures only |
| xAI chat / Responses       | Grok; reasoning selects Responses                             | conversationId on both paths               | Returned reads; writes unknown                              | Experimental; credential-free fixtures only |
| Cloudflare Workers AI chat | Three listed eligible model IDs                               | sessionAffinity header                     | Returned reads; writes unknown                              | Experimental; credential-free fixtures only |

Explicit Ollama `host` takes precedence over ambient `OLLAMA_HOST` and is preserved
verbatim even with `IS_SANDBOX=true`. Omitted hosts retain ambient and sandbox defaults.
Construction and streaming do not modify either environment variable.
This is a breaking sandbox behavior change: explicit localhost is no longer
rewritten to host.docker.internal, and OLLAMA_HOST cannot override it. Before
agent adoption, update the sandbox configuration/host resolution to select a
container-reachable explicit endpoint (or omit host and use OLLAMA_HOST).

The bounded native checkpoint list is intentionally conservative. The linked
Anthropic guide was checked on 2026-11-28: the resolver includes
Opus/Sonnet/Haiku 5.5, Opus/Sonnet 5, Opus 4.7/4.8 and Fable/Mythos 5 variants.
These are documented eligibility assertions, not live availability verification. Opus 4.1 and
original Claude 4 IDs describe historical support, not current availability on
Anthropic-operated platforms; consult the linked Anthropic guide for retirement
and current models. New model families require resolver evidence before controls
are accepted. Never infer a zero from omitted metadata.

For an explicitly selected API configuration and model, build then run
`npm run probe:cache -- /private/path/provider.json exact-model-id [prefix-tokens]`.
The optional synthetic prefix size defaults to approximately 4096 tokens (repeated words),
is bounded by configured context and 16000 tokens, and must be adjusted for actual
model tokenization/minimums. Eligible checkpoint paths set a stable checkpoint.
The probe performs two paid requests with a synthetic prefix and prints only usage
records. It uses the supplied credential/endpoint selection without account
discovery. Plan mode requires the application's credential source and is rejected.
This prefix probe does not establish live tool-turn or agent /usage acceptance;
those gates remain pending. Do not store credentials or raw config in receipts.

### Phase 9 offline evidence gate

The default live gate covers exactly nine supported access modes and
paired scripted/real-model outcomes. Run its offline gates with:

```sh
node scripts/verify-phase9-evidence.mjs live /path/to/current-candidate/manifest.json
node scripts/verify-phase9-evidence.mjs eval ../../evidence/coverage-evidence/manifest.json
```

The runner freezes the signed provider candidate before collecting fresh receipts
with its exact packed artifact and the pinned agent commit. Sanitized receipts
and reports live in the tracked meta-repo evidence directory outside this source
worktree. Historical receipts retain their original pins and cannot verify a newer
candidate. No account discovery or paid requests occur in these gates.

The default `live` gate requires exactly the nine modes listed below, without
missing, duplicate or unsupported rows. `live-bedrock` is retired and fails with
migration guidance. `live-non-bedrock` remains available solely to read immutable
earlier acceptance records: it retains the original `scope: "non-bedrock"` and
`deferred.bedrock` requirements and historical deferral output. It does not
recertify those receipts for the removal commit. Whole-spec acceptance still
requires the removal and subsequent agent adoption slices. No Bedrock live
validation passed; future reintroduction requires a separate provider spec.
The CLI default manifest remains `evidence/phase9/manifest.json`; its empty lists
intentionally fail. All matrix rows remain experimental until exact-candidate
evidence is accepted for the selected model and transport.

Pin full 40-character `providersCommit`, `agentCommit`, and `baselineAgentCommit`
and a UTC `notBefore` in the manifest. Each `live`/`eval` entry is
`{ "path": "relative-artifact.json", "sha256": "<64 hex characters>" }`.
Digests detect artifact drift; they do not authenticate operator assertions.
The candidate pack's `0.1.4` label came from unbumped source: the exact producer
commit is authoritative. Published providers `0.7.0` compatibility passed;
that installation evidence does not establish real-model cache acceptance.

Each live artifact wraps the integrated agent `runCacheUsageProbe` receipt as
`receipt`, with `kind: "real-model"`, `mode`, `providersCommit`, exact `model`,
SHA-256 `configurationIdentity` (sanitized configuration), `authMode`, and
`counterVisibility: "observable" | "unavailable"`. Required modes are
`anthropic`, `ollama`, `openrouter`, `openai-api`, `openai-plan`,
`meta`, `gemini`, `xai`, and `cloudflare`. Auth modes are `api-key`, `none` (Ollama), or `chatgpt` (plan).
Keep account names, tokens, raw config and prompts out of artifacts.

For the probe's fresh disposable session, include
`sessionUsageDelta: { sessionId, before: 0, after, read }`, with `after` and
`read` equal to the receipt's observed session cache reads. When counters are
unavailable, set `after` and `read` to JSON `null` and include
`endpointLimitation`; the receipt
must retain unavailable completeness and pending status. This is evidence of
unknown usage, not a verified cache hit. Observable paths require a complete,
positive second-request read, matching attempt totals and session measurements,
and the same session's `/usage` output. Fresh-session totals must equal reads
across all attempts, including first requests and retries. Unavailable counters
must also be absent from individual attempts; a reported zero is not unknown.
OpenRouter also requires the observed
second-request upstream. Misses, failed runs, and missing evidence fail the gate;
retain unsuccessful receipts separately for diagnosis. The provider prefix-only
probe cannot satisfy this gate. Checkpoint selection has an offline regression
fixture, but model eligibility, retention spellings, resource ownership, upstream
routing, affinity, and native model-ID availability still require selected live
configurations before claiming verification.

Each eval artifact contains `kind` (`scripted` or `real-model`), pinned
`baselineAgentCommit`, `agentCommit`, `providersCommit`, and raw Phase 6
`baseline`/`candidate` reports. Real-model pairs also record `authMode`.
The gate requires both kinds, the four Phase 6 tasks, identical schedules,
fixture versions and effective configuration identity, then derives pass rates
from scheduled trials. Missing trials stay in the denominator. Per-task and
overall regressions fail; scripted trials must all pass. The existing spec
`scripted-baseline.json` and `scripted-cache-usage*.json` establish an **8/8
scripted comparison only** and cannot replace a real-model pair. Real reports
select the provider by `settings.default` in `settings.providers[]`; its
`defaultModel` must be present in that provider's model list.
No live receipts are shipped with this implementation.

The xAI Chat Completions path requests streamed counters with
`stream_options: { include_usage: true }`, as required by the
[xAI cost tracking guide](https://docs.x.ai/developers/cost-tracking).
Actual counters and cache hits on this candidate still require a live retest.

Gemini streaming requests now send `stream_options: { include_usage: true }`
through the provider request builder, following Google's
[OpenAI compatibility documentation](https://aistudio.google.com/docs/openai).
Wire fixtures cover this option on signed tool continuation and preserve omitted,
zero and positive cache reads from usage-only compatibility chunks. Native Gemini
usage coverage remains in place. An operator-reported diagnostic with an injected
option on gemini-3.8-flash completed one lookup and two requests, reporting 9069
cached input tokens on the second request and in session usage. That diagnostic
is not production acceptance: the packed candidate still requires a live retest.
All adapter rows remain experimental; missing live receipts still fail the gate.

### Cloudflare prepaid gateway routing

Set `gatewayId` explicitly to route through an existing gateway in the configured
account. The account-scoped URL and Bearer token stay the same; every request,
tool continuation and retry includes `cf-aig-gateway-id`. Omission keeps direct
Workers AI routing. There is no fallback to direct billing after gateway errors.

```json
{
  "name": "cloudflare",
  "type": "cloudflare",
  "accountId": "your-account-id",
  "apiKey": "your-api-token",
  "gatewayId": "propio",
  "defaultModel": "cf/deepseek-ai/deepseek-v4.1-flash-1017",
  "models": [
    {
      "name": "DeepSeek",
      "key": "cf/deepseek-ai/deepseek-v4.1-flash-1017",
      "contextWindowTokens": 1048576
    }
  ]
}
```

Gateway identifiers accept 1–64 ASCII letters, digits, underscores or hyphens.
To use prepaid credits, configure the gateway's Workers AI setting for Unified
billing as described in [Cloudflare's Workers AI gateway guide](https://developers.cloudflare.com/ai-gateway/usage/providers/workersai/).
Gateway response caching is separate from model prompt caching; disable response
caching when collecting model cache evidence. Gateway routing guarantees no hit.
The exact [DeepSeek model](https://developers.cloudflare.com/workers-ai/models/deepseek-v4.1-flash-1017/)
and its `cf/` spelling now advertise implicit caching based on documented cached
input support. Streaming requests ask for usage via `stream_options.include_usage`;
missing counters remain unknown. All combinations remain experimental pending
exact-candidate live receipts. Selected-account diagnosis on Gemini 3.8 Flash and
Cloudflare DeepSeek V4.1 Flash 1017 led to the usage-request and prepaid gateway
repairs above; successful historical observations do not certify a newer commit.
The coverage-evidence gate requires fresh integrated tool-turn and session receipts
for all nine supported modes, plus both outcome comparisons. Historical observations
retain their original pins; no new live observations are claimed by removal.

## License

MIT

## Package compatibility and version policy

Providers releases independently of the agent workspace. The supported library
entry is the curated ESM root `@propio-ai/providers`; internal deep imports are
not public API. Node.js >=20 remains the providers engine policy, independently
of the CLI's engine requirements. Configuration loaders require explicit paths;
applications own configuration discovery and credential storage. Pass explicit
credentials and options to avoid the documented environment fallbacks. Importing
the package and constructing adapters does not load an application's configuration.

The existing semantic-release configuration releases from `main` with `v` tags:
Conventional Commit fixes produce patch releases, features produce minor releases,
and breaking changes produce major releases; reverts explicitly produce patches.
The source manifest version alone is not a release receipt. Use the release tag,
lockfile resolution and packed integrity to identify an artifact. This contract
slice keeps the existing version and provider API, including the factory's
positional arguments and async iterable stream events.

Run `npm run verify:primitive-packages -- provider-contract provider` to pack and
install a candidate in a fresh temporary production consumer, compile its public
NodeNext types and exercise concurrent adapters with deterministic fetch responses.
Only the candidate and its declared dependencies are installed for runtime;
Node type definitions are added for compilation. The compiler comes from the
producer's development tooling. The harness clears `NODE_PATH` and `NODE_OPTIONS`,
uses a fresh npm cache, rejects internal deep imports and prints artifact digests
and tool versions. The runner supplies `PRIMITIVE_PACKAGES_COMMIT` with the reviewed
commit when collecting evidence; a null value does not certify a revision.
This synthetic consumer proves packaging and isolation for explicit OpenAI API
adapters, not live API acceptance or second-production-consumer maturity.

### Compact Responses continuation

Responses adapters now write a private `propio.responses-replay` version 1
envelope in `reasoningContent`. Ordered entries reference canonical tool calls
by call ID, retaining exact noncanonical argument strings and provider metadata.
Persist `toolCalls` alongside this opaque string without changing IDs or arguments.
Legacy replay arrays remain readable. Unsupported versions and missing call
references fail before submission. This state belongs only in private conversation
storage, never model-visible text or ordinary diagnostics. Older provider releases
cannot read the new envelope; validate a candidate package before consumer rollout.
Publication remains a separate manual release checkpoint.
