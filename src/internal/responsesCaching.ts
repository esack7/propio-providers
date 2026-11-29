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
  const automatic = openai
    ? [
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
    explicit: openai && id === "gpt-5.5",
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
    !("promptCacheKey" in options || "promptCacheRetention" in options)
  )
    return;
  const support = responsesCacheSupport(provider, request.model);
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
    (!["in-memory", "24h"].includes(options.promptCacheRetention) ||
      (options.promptCacheRetention === "24h" && !support.extended))
  )
    throw new ProviderInvalidRequestError(
      "promptCacheRetention is not supported for the selected model; use in-memory or omit it",
    );
}

export function responsesCacheFields(
  request: ChatRequest,
): Record<string, unknown> {
  const options = request.providerOptions;
  return {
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
