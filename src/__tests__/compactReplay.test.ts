import {
  encodeResponsesReplay,
  decodeResponsesReplay,
} from "../internal/responsesReplay.js";

it("stores reconstructible payload once and preserves exact wire fields and legacy arrays", () => {
  const calls = [
    { id: "call", function: { name: "lookup", arguments: { q: "payload" } } },
  ];
  for (const argumentsText of ['{"q":"payload"}', '{ "q" : "payload" }']) {
    const items = [
      { type: "reasoning", encrypted_content: "opaque" },
      {
        type: "function_call",
        id: "item",
        call_id: "call",
        name: "lookup",
        arguments: argumentsText,
        status: "completed",
      },
    ];
    const encoded = encodeResponsesReplay(items, calls);
    expect(decodeResponsesReplay(JSON.parse(encoded), calls)).toEqual(items);
    expect(decodeResponsesReplay(items, calls)).toEqual(items);
    if (argumentsText === '{"q":"payload"}')
      expect(encoded).not.toContain("payload");
  }
});

it("refuses missing references and unsupported versions", () => {
  expect(() =>
    decodeResponsesReplay(
      { format: "propio.responses-replay", version: 2, items: [] },
      [],
    ),
  ).toThrow();
  expect(() =>
    decodeResponsesReplay(
      {
        format: "propio.responses-replay",
        version: 1,
        items: [{ call: "absent", fields: {} }],
      },
      [],
    ),
  ).toThrow();
});
