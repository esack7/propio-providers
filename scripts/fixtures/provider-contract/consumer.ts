import { verifyReplay } from "./replay.js";
import assert from "node:assert/strict";
import {
  createProvider,
  type LLMProvider,
  type ProviderConfig,
  type ChatStreamEvent,
} from "@propio-ai/providers";

const calls: { key: string; model: string; input: unknown }[] = [];
globalThis.fetch = async (_url, init) => {
  const key = new Headers(init?.headers).get("authorization")!;
  const body = JSON.parse(String(init?.body));
  calls.push({ key, model: body.model, input: body.input });
  const events = [
    { type: "response.output_text.delta", delta: key },
    {
      type: "response.completed",
      response: { status: "completed", output: [] },
    },
  ];
  return new Response(
    events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
    {
      headers: { "content-type": "text/event-stream" },
    },
  );
};
function owner(id: string): LLMProvider {
  const config: ProviderConfig = {
    name: id,
    type: "openai",
    apiKey: id,
    defaultModel: id,
    models: [{ name: id, key: id, contextWindowTokens: 4096 }],
  };
  const provider = createProvider(config);
  config.apiKey = "mutated";
  config.models[0].contextWindowTokens = 1;
  return provider;
}
const a = owner("owner-a");
const b = owner("owner-b");
assert.equal(calls.length, 0, "construction must not submit requests");
async function run(provider: LLMProvider, id: string) {
  const events: ChatStreamEvent[] = [];
  for await (const event of provider.streamChat({
    model: id,
    messages: [{ role: "user", content: id }],
  }))
    events.push(event);
  assert.equal(
    events
      .filter((event) => "type" in event && event.type === "assistant_text")
      .map((event) => ("delta" in event ? event.delta : ""))
      .join(""),
    `Bearer ${id}`,
  );
  assert.ok(
    events.some((event) => "type" in event && event.type === "terminal"),
  );
}
await Promise.all([run(a, "owner-a"), run(b, "owner-b")]);
await run(b, "owner-b");
assert.deepEqual(
  calls.map(({ key, model }) => ({ key, model })),
  [
    { key: "Bearer owner-a", model: "owner-a" },
    { key: "Bearer owner-b", model: "owner-b" },
    { key: "Bearer owner-b", model: "owner-b" },
  ],
);
assert.ok(JSON.stringify(calls[0].input).includes("owner-a"));
assert.ok(!JSON.stringify(calls[0].input).includes("owner-b"));
const internalEntry = "@propio-ai/providers/dist/index.js";
await assert.rejects(import(internalEntry), {
  code: "ERR_PACKAGE_PATH_NOT_EXPORTED",
});
console.log(
  "Packed ESM runtime, NodeNext declarations and independent explicit owners passed",
);

await verifyReplay();
