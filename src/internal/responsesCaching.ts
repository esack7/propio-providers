import { ProviderInvalidRequestError, type ChatRequest } from "../types.js";

// Extended-retention IDs from the OpenAI prompt-caching guide. Keep this
// independent of routing-key support: variants need not share retention policies.
const extendedRetentionModels = new Set([
  "gpt-5.5",
  "gpt-5.5-pro",
  "gpt-5.4",
  "gpt-5.2",
  "gpt-5.1-codex-max",
  "gpt-5.1",
  "gpt-5.1-codex",
  "gpt-5.1-codex-mini",
  "gpt-5.1-chat-latest",
  "gpt-5",
  "gpt-5-codex",
  "gpt-4.1",
]);

/** Known Responses families accept routing keys independently of retention. */
export function responsesCacheSupport(provider: string, model: string) {
  const id = model.replace(/-\d{4}-\d{2}-\d{2}$/, "");
  const openai = provider === "openai";
  const family = id.split("-");
  const generation = /^gpt-(\d+)(?:\.(\d+))?(?:-|$)/.exec(id);
  const modern =
    openai &&
    !!generation &&
    (Number(generation[1]) >= 6 ||
      (Number(generation[1]) === 5 && Number(generation[2]) >= 6));
  const automatic = openai
    ? modern ||
      [
        "gpt-4o",
        "gpt-4.1",
        "gpt-5",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.3",
        "gpt-5.4",
        "gpt-5.5",
      ].some((base) => id === base || id.startsWith(`${base}-`)) ||
      ["o1", "o3", "o4"].includes(family[0])
    : provider === "meta" && id === "muse-spark-1.1";
  return {
    automatic,
    explicit: modern,
    legacy24Only: openai && ["gpt-5.5", "gpt-5.5-pro"].includes(id),
    extended: automatic && (!openai || extendedRetentionModels.has(id)),
  };
}

export function validateResponsesCacheOptions(
  request: ChatRequest,
  provider: string,
): void {
  const options = request.providerOptions;
  if (
    !options ||
    !(
      "promptCacheKey" in options ||
      "promptCacheRetention" in options ||
      "promptCacheOptions" in options
    )
  )
    return;
  const support = responsesCacheSupport(provider, request.model);
  validateLifetimeOptions(request, support.explicit);
  if (!support.automatic)
    throw new ProviderInvalidRequestError(
      "Selected model/transport has no documented cache controls; omit cache options",
    );
  if (
    "promptCacheKey" in options &&
    options.promptCacheKey !== undefined &&
    (typeof options.promptCacheKey !== "string" ||
      !options.promptCacheKey.trim() ||
      options.promptCacheKey.length > 64)
  )
    throw new ProviderInvalidRequestError(
      "promptCacheKey must be a nonempty string of at most 64 characters",
    );
  if (
    "promptCacheRetention" in options &&
    options.promptCacheRetention !== undefined &&
    (support.explicit ||
      (support.legacy24Only && options.promptCacheRetention !== "24h") ||
      !["in-memory", "24h"].includes(options.promptCacheRetention) ||
      (options.promptCacheRetention === "24h" && !support.extended))
  )
    throw new ProviderInvalidRequestError(
      "promptCacheRetention is not supported for the selected model; GPT-5.5 requires 24h, GPT-5.6+ requires promptCacheOptions.ttl",
    );
}

export function responsesCacheFields(
  request: ChatRequest,
): Record<string, unknown> {
  const options = request.providerOptions;
  return {
    ...(request.cacheCheckpoint
      ? {
          prompt_cache_options: {
            mode: "explicit",
            ...(options && "promptCacheOptions" in options
              ? options.promptCacheOptions
              : {}),
          },
        }
      : options && "promptCacheOptions" in options && options.promptCacheOptions
        ? { prompt_cache_options: options.promptCacheOptions }
        : {}),
    ...(options &&
    "promptCacheKey" in options &&
    options.promptCacheKey !== undefined
      ? { prompt_cache_key: options.promptCacheKey }
      : {}),
    ...(options &&
    "promptCacheRetention" in options &&
    options.promptCacheRetention !== undefined
      ? {
          prompt_cache_retention:
            options.promptCacheRetention === "in-memory"
              ? "in_memory"
              : options.promptCacheRetention,
        }
      : {}),
  };
}

function validateLifetimeOptions(request: ChatRequest, modern: boolean): void {
  const options = request.providerOptions;
  if (
    !options ||
    !("promptCacheOptions" in options) ||
    options.promptCacheOptions === undefined
  )
    return;
  const value = options.promptCacheOptions;
  if (
    !modern ||
    !isLifetimeOptions(value) ||
    !cacheModeMatchesCheckpoint(value.mode, !!request.cacheCheckpoint)
  ) {
    throw new ProviderInvalidRequestError(
      "promptCacheOptions requires GPT-5.6+ Responses, mode implicit or explicit, and ttl 30m or 12h; explicit mode requires cacheCheckpoint",
    );
  }
}

function cacheModeMatchesCheckpoint(
  mode: "implicit" | "explicit" | undefined,
  hasCheckpoint: boolean,
): boolean {
  if (mode === undefined) return true;
  return (mode === "explicit") === hasCheckpoint;
}

function isLifetimeOptions(value: unknown): boolean {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const options = value as Record<string, unknown>;
  return (
    Object.keys(options).every((key) => ["mode", "ttl"].includes(key)) &&
    (options.mode === undefined ||
      ["implicit", "explicit"].includes(options.mode as string)) &&
    (options.ttl === undefined ||
      ["30m", "12h"].includes(options.ttl as string))
  );
}
