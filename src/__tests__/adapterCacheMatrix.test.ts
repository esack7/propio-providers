import { readFileSync } from "node:fs";
import { providerTypes, createProvider } from "../factory.js";
import type { ProviderConfig } from "../config.js";

const rows = [
  ["anthropic", "claude-opus-4-1", "messages", "checkpoint"],
  ["bedrock", "amazon.nova-pro-v1:0", "converse_stream", "checkpoint"],
  ["ollama", "local", "ollama_chat", undefined],
  ["openrouter", "openai/gpt-4.1", "chat_completions", "implicit"],
  ["openai", "gpt-4.1", "responses", "implicit"],
  ["openai-chatgpt", "selected", "chatgpt_responses", "implicit"],
  ["meta", "muse-spark-1.1", "responses", "implicit"],
  ["gemini", "gemini-2.5-pro", "chat_completions", "reference"],
  ["xai", "grok-4", "chat_completions_or_responses", "implicit"],
  ["cloudflare", "cf/moonshotai/kimi-k2.6", "chat_completions", "implicit"],
] as const;

type MatrixRow = (typeof rows)[number];
type AccessMode = MatrixRow[0];

function matrixConfig(mode: AccessMode, model: string): ProviderConfig {
  return {
    name: mode,
    type: mode === "openai-chatgpt" ? "openai" : mode,
    apiKey: mode === "openai-chatgpt" ? undefined : "fixture",
    accountId: "fixture",
    region: "us-east-1",
    ...(mode === "openai-chatgpt"
      ? { auth: { mode: "chatgpt", accountId: "fixture" } }
      : {}),
    defaultModel: model,
    models: [{ name: model, key: model, contextWindowTokens: 8192 }],
  } as ProviderConfig;
}

function expectedCaching(mode: AccessMode, mechanism: MatrixRow[3]) {
  const controls: Record<AccessMode, string[]> = {
    anthropic: ["cacheCheckpoint"],
    bedrock: ["cacheCheckpoint"],
    ollama: [],
    openrouter: ["sessionId"],
    openai: ["promptCacheKey", "promptCacheRetention"],
    "openai-chatgpt": [],
    meta: ["promptCacheKey", "promptCacheRetention"],
    gemini: ["cachedContent"],
    xai: ["conversationId"],
    cloudflare: ["sessionAffinity"],
  };
  return {
    support:
      mode === "ollama" || mode === "openai-chatgpt" ? "unknown" : "supported",
    mechanisms: expectedMechanisms(mode, mechanism),
    controls: controls[mode],
    readTokens: mode === "ollama" ? "unknown" : "supported",
    writeTokens: ["anthropic", "bedrock", "openrouter"].includes(mode)
      ? "supported"
      : "unknown",
  };
}

function expectedMechanisms(mode: AccessMode, mechanism: MatrixRow[3]) {
  if (mode === "bedrock") return ["implicit", "checkpoint"];
  if (mode === "gemini") return ["implicit", "reference"];
  return mechanism ? [mechanism] : [];
}

test.each(rows)("factory matrix: %s", (mode, model, transport, mechanism) => {
  const provider = createProvider(
    matrixConfig(mode, model),
    undefined,
    undefined,
    false,
    undefined,
    {
      openAiCredentialSource: () => ({ getAccessToken: async () => "fixture" }),
    },
  );
  const features = provider.getCapabilities().features!;
  expect(features.model).toBe(model);
  expect(features.transport).toBe(transport);
  expect(features.promptCaching).toEqual(expectedCaching(mode, mechanism));
  expect(features.requestControls).toEqual({
    toolChoice: ["ollama", "openai-chatgpt"].includes(mode)
      ? "unsupported"
      : "supported",
    outputTokenLimit: mode === "openai-chatgpt" ? "unsupported" : "supported",
  });
  expect({
    toolCalling: features.toolCalling,
    parallelToolCalls: features.parallelToolCalls,
    exposedReasoning: features.exposedReasoning,
    structuredOutput: features.structuredOutput,
    usage: features.usage,
  }).toEqual({
    toolCalling: mode === "anthropic" ? "supported" : "unknown",
    parallelToolCalls: mode === "anthropic" ? "supported" : "unknown",
    exposedReasoning: mode === "anthropic" ? "supported" : "unknown",
    structuredOutput: "unknown",
    usage: "supported",
  });
  expect(provider.getCapabilities("unknown-model").features?.model).toBe(
    "unknown-model",
  );
});

test("matrix covers factory types, access modes and README rows", () => {
  expect(rows.map(([mode]) => mode).sort()).toEqual(
    [...providerTypes, "openai-chatgpt"].sort(),
  );
  const readme = readFileSync(
    new URL("../../README.md", import.meta.url),
    "utf8",
  );
  const table = readme.split("## Adapter cache matrix")[1]!.split("\n\n")[2]!;
  const labels = [
    "Anthropic Messages",
    "Bedrock ConverseStream",
    "Ollama chat",
    "OpenRouter chat",
    "OpenAI API Responses",
    "OpenAI ChatGPT Responses",
    "Meta Responses",
    "Gemini compatibility chat",
    "xAI chat / Responses",
    "Cloudflare Workers AI chat",
  ];
  expect(table.split("\n").filter((line) => line.startsWith("|")).length).toBe(
    rows.length + 2,
  );
  const tableRows = table.split("\n").filter((line) => line.startsWith("|"));
  for (const row of tableRows)
    expect(row.split("|").slice(1, -1)).toHaveLength(5);
  expect(tableRows[0]!.split("|")[5]!.trim()).toBe("Status / evidence");
  for (const row of tableRows.slice(2))
    expect(row.split("|")[5]!.trim()).toBe(
      "Experimental; credential-free fixtures only",
    );
  for (const label of labels) expect(table).toContain(label);
});
