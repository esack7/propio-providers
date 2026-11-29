// Opt-in only: caller selects configuration, account binding, and exact model.
import { readFile } from "node:fs/promises";
import { createProvider } from "../dist/index.js";
const [file, model] = process.argv.slice(2);
if (!file || !model)
  throw new Error(
    "Usage: node scripts/cache-probe.mjs provider.json exact-model-id",
  );
const config = JSON.parse(await readFile(file, "utf8"));
if (!config.models.some((entry) => entry.key === model))
  throw new Error("Select a configured model explicitly");
if (config.auth?.mode === "chatgpt")
  throw new Error(
    "Plan access requires the application's caller-owned credential source",
  );
const provider = createProvider(config, model);
const messages = [
  { role: "system", content: "Use this synthetic reference. ".repeat(5000) },
  { role: "user", content: "Reply OK." },
];
for (let step = 1; step <= 2; step++) {
  const usage = [];
  for await (const event of provider.streamChat({
    model,
    messages,
    onTraceEvent: (event) => {
      if (event.type === "provider_usage_reported") usage.push(event);
    },
  }))
    void event;
  console.log(
    JSON.stringify({
      step,
      model,
      usage,
      evidence: "prefix-only probe; tool-turn acceptance pending",
    }),
  );
}
