// Opt-in only: caller selects configuration, account binding, and exact model.
import { readFile } from "node:fs/promises";
import { realpathSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
async function main() {
  // This artifact exists after build; source-only quality checks must not resolve it.
  const providerModuleUrl = pathToFileURL(
    resolve(dirname(fileURLToPath(import.meta.url)), "../dist/index.js"),
  );
  const { createProvider, withProviderTracing } = await import(
    providerModuleUrl.href
  );
  const [file, model, prefixTokensArg = "4096"] = process.argv.slice(2);
  if (!file || !model)
    throw new Error(
      "Usage: node scripts/cache-probe.mjs provider.json exact-model-id [prefix-tokens]",
    );
  const config = JSON.parse(await readFile(file, "utf8"));
  if (!config.models.some((entry) => entry.key === model))
    throw new Error("Select a configured model explicitly");
  if (config.auth?.mode === "chatgpt")
    throw new Error(
      "Plan access requires the application's caller-owned credential source",
    );
  const provider = createProvider(config, model);
  const prefixTokens = Number(prefixTokensArg);
  const selected = config.models.find((entry) => entry.key === model);
  if (
    !Number.isSafeInteger(prefixTokens) ||
    prefixTokens < 1 ||
    prefixTokens > Math.min(16000, selected.contextWindowTokens - 1024)
  )
    throw new Error(
      "prefix tokens must fit the selected context minus 1024, capped at 16000",
    );
  await runCacheProbe({ provider, model, prefixTokens, withProviderTracing });
}

export async function runCacheProbe({
  provider,
  model,
  prefixTokens,
  withProviderTracing,
  write = console.log,
}) {
  const traced = withProviderTracing(provider);
  const sessionId = randomUUID();
  const runId = randomUUID();
  const turnId = randomUUID();
  const cacheCheckpoint = provider
    .getCapabilities(model)
    .features?.promptCaching.controls.includes("cacheCheckpoint")
    ? { systemMessageIndex: 0 }
    : undefined;
  const messages = [
    { role: "system", content: " reference".repeat(prefixTokens) },
    { role: "user", content: "Reply OK." },
  ];
  for (let step = 1; step <= 2; step++) {
    const usage = [];
    for await (const event of traced.streamChat({
      model,
      trace: {
        sessionId,
        runId,
        turnId,
        requestId: randomUUID(),
        operationId: randomUUID(),
        purpose: "answer",
      },
      messages,
      cacheCheckpoint,
      onTraceEvent: (event) => {
        if (event.type === "provider_usage_reported") usage.push(event);
      },
    }))
      void event;
    write(
      JSON.stringify({
        step,
        model,
        usage,
        evidence: "prefix-only probe; tool-turn acceptance pending",
      }),
    );
  }
}

// Node resolves the module's symlinks, including macOS's /var -> /private/var.
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href
)
  await main();
