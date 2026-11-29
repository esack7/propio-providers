import { ProviderInvalidRequestError, type ChatRequest } from "../types.js";

/** Documented Responses families; unknown IDs retain ordinary request defaults. */
export function responsesCacheSupport(provider: string, model: string) {
  const id = model.replace(/-\d{4}-\d{2}-\d{2}$/, "");
  const openai = provider === "openai";
  const automatic = openai
    ? /^(?:gpt-4o(?:-mini)?|gpt-4\.1(?:-mini|-nano)?|gpt-5(?:\.[1-5])?(?:-mini|-nano|-codex)?|o[134](?:-mini)?)$/.test(
        id,
      )
    : provider === "meta" && id === "muse-spark-1.1";
  return {
    automatic,
    explicit: openai && id === "gpt-5.5",
    extended: automatic && (!openai || /^gpt-5\.[1-5]$/.test(id)),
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
      ? { prompt_cache_retention: options.promptCacheRetention }
      : {}),
  };
}
