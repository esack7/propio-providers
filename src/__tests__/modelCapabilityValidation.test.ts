import { createProvider } from "../factory.js";
import { validateProvidersConfig } from "../configValidation.js";
import { checkpointSupport } from "../internal/cacheCheckpoints.js";
import type { ProviderConfig } from "../config.js";

test.each([{ tools: "supported" }, { toolCalling: "yes" }])(
  "both configuration entry points identify invalid capability %j",
  (capabilities) => {
    const config = {
      name: "local",
      type: "ollama",
      defaultModel: "local",
      models: [
        {
          key: "local",
          name: "local",
          contextWindowTokens: 8192,
          capabilities,
        },
      ],
    };
    const field = Object.keys(capabilities)[0]!;
    expect(() => createProvider(config as ProviderConfig)).toThrow(
      `capabilities.${field}`,
    );
    expect(() =>
      validateProvidersConfig({ default: "local", providers: [config] }),
    ).toThrow(`capabilities.${field}`);
  },
);

test.each(["opus", "sonnet", "haiku"])(
  "documented Claude %s 5.5 checkpoints",
  (family) => {
    expect(checkpointSupport("anthropic", `claude-${family}-5-5`)).toBe(
      "claude",
    );
    expect(
      checkpointSupport("bedrock", `global.anthropic.claude-${family}-5-5`),
    ).toBe("claude");
    expect(
      checkpointSupport("anthropic", `claude-${family}-6`),
    ).toBeUndefined();
  },
);
