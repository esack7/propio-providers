import { responsesCacheSupport } from "./responsesCaching.js";
import { ProviderInvalidRequestError, type ChatRequest } from "../types.js";

/** Deliberately bounded eligibility; future IDs remain usable without controls. */
export function checkpointSupport(
  provider: string,
  model: string,
): "claude" | "nova" | "responses" | undefined {
  if (provider === "openrouter") {
    if (model.startsWith("anthropic/"))
      return checkpointSupport(
        "anthropic",
        model.slice(10).replace(/-4\.([56])$/, "-4-$1"),
      );
  }
  if (responsesCacheSupport(provider, model).explicit) return "responses";
  if (
    provider === "anthropic" &&
    /^claude-(?:(?:sonnet|opus|haiku)-5-5|(?:sonnet|opus)-5|opus-4-(?:7|8)|(?:fable|mythos)-5(?:-[12])?|mythos-preview|(?:sonnet|opus|haiku)-4-(?:5|6)|(?:sonnet|opus)-4|opus-4-1)(?:$|-\d{8}$)/.test(
      model,
    )
  )
    return "claude";
  if (provider !== "bedrock") return undefined;
  const id = model.replace(/^(?:us|eu|apac|global)\./, "");
  if (
    /^anthropic\.claude-(?:(?:sonnet|opus|haiku)-5-5|(?:sonnet|opus)-5|opus-4-(?:7|8)|(?:fable|mythos)-5(?:-[12])?|sonnet-4-6|opus-4-6-v1|opus-4-1-20250805-v1:0|sonnet-4-20250514-v1:0|opus-4-20250514-v1:0|(?:sonnet-4-5-20250929|opus-4-5-20251101|haiku-4-5-20251001)-v1:0)$/.test(
      id,
    )
  )
    return "claude";
  if (/^amazon\.nova-(?:(?:micro|lite|pro)-v1:0|2-lite-v1:0)$/.test(id))
    return "nova";
  return undefined;
}

export function validateCacheCheckpoint(
  request: ChatRequest,
  provider: string,
): void {
  const boundary = request.cacheCheckpoint;
  if (boundary === undefined) return;
  const fail = (message: string): never => {
    throw new ProviderInvalidRequestError(`cacheCheckpoint: ${message}`);
  };
  if (
    !boundary ||
    typeof boundary !== "object" ||
    Object.keys(boundary).some(
      (key) => !["systemMessageIndex", "ttl"].includes(key),
    )
  )
    fail("expected { systemMessageIndex, ttl? }");
  const systems = request.messages.filter(
    (message) => message.role === "system",
  );
  if (
    !Number.isSafeInteger(boundary.systemMessageIndex) ||
    boundary.systemMessageIndex < 0 ||
    !systems[boundary.systemMessageIndex]?.content.trim()
  )
    fail("systemMessageIndex must identify a nonempty system message");
  const support = checkpointSupport(provider, request.model);
  if (!support)
    fail(
      "selected model/transport has no documented checkpoint support; omit the checkpoint",
    );
  if (
    boundary.ttl !== undefined &&
    boundary.ttl !== "5m" &&
    boundary.ttl !== "1h"
  )
    fail("ttl must be 5m or 1h");
  if (support === "responses" && boundary.ttl !== undefined)
    fail(
      "Responses breakpoints do not accept ttl; use providerOptions.promptCacheOptions.ttl",
    );
  if (support === "nova" && boundary.ttl === "1h")
    fail("Nova supports only the default 5m TTL");
}
