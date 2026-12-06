import type { ChatToolCall } from "../types.js";
import { serializeToolArguments } from "./shared.js";

type Item = Record<string, unknown>;

/** Private continuation codec. References omit only bytes recoverable from calls. */
export function encodeResponsesReplay(
  items: Item[],
  calls: ChatToolCall[],
): string {
  return JSON.stringify({
    format: "propio.responses-replay",
    version: 1,
    items: items.map((item) => {
      if (item.type !== "function_call" || typeof item.call_id !== "string")
        return { item };
      const call = calls.find((candidate) => candidate.id === item.call_id);
      if (
        !call ||
        typeof item.name !== "string" ||
        typeof item.arguments !== "string"
      )
        return { item };
      const fields = { ...item };
      if (fields.name === call.function.name) delete fields.name;
      if (fields.arguments === serializeToolArguments(call.function.arguments))
        delete fields.arguments;
      delete fields.call_id;
      return { call: call.id, fields };
    }),
  });
}

export function decodeResponsesReplay(
  value: unknown,
  calls: ChatToolCall[],
): Item[] {
  if (Array.isArray(value)) return value;
  if (!value || typeof value !== "object") return [];
  const envelope = value as Item;
  if (envelope.format !== "propio.responses-replay") return [];
  if (envelope.version !== 1 || !Array.isArray(envelope.items))
    throw new Error("Unsupported Responses replay version or items");
  return envelope.items.map(
    (entry: { item?: Item; call?: string; fields?: Item }) => {
      if (entry.item) return entry.item;
      const call = calls.find((candidate) => candidate.id === entry.call);
      if (!call || !entry.fields)
        throw new Error("Missing Responses replay call");
      return {
        name: call.function.name,
        arguments: serializeToolArguments(call.function.arguments),
        ...entry.fields,
        call_id: call.id,
      };
    },
  );
}
