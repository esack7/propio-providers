import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createProvider, providerTypes } from "../factory.js";
import { validateProvidersConfig } from "../configValidation.js";
import {
  loadProvidersConfig,
  loadProvidersConfigAsync,
} from "../configFile.js";
import type { ProviderConfig } from "../config.js";

const migration =
  /Bedrock.*removed.*Remove.*explicitly select a supported provider/;
const legacy = {
  name: "retired",
  type: "bedrock",
  defaultModel: "legacy-model",
  models: [{ name: "Legacy", key: "legacy-model", contextWindowTokens: 8192 }],
};

test("untyped factory input rejects Bedrock before model access, credentials or network", () => {
  const fetch = jest.spyOn(globalThis, "fetch").mockImplementation(async () => {
    throw new Error("Unexpected network request");
  });
  const credentials = jest.fn();
  const models = jest.fn(() => {
    throw new Error("model resolution must not run");
  });
  const config = {
    ...legacy,
    get models() {
      return models();
    },
  };
  try {
    expect(() =>
      createProvider(
        config as unknown as ProviderConfig,
        undefined,
        undefined,
        false,
        undefined,
        {
          openAiCredentialSource: credentials,
        },
      ),
    ).toThrow(migration);
    expect(models).not.toHaveBeenCalled();
    expect(credentials).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
    expect(providerTypes).not.toContain("bedrock");
  } finally {
    fetch.mockRestore();
  }
});

test.each(["retired", "local"])(
  "sync and async loaders reject legacy entries when default is %s",
  async (selected) => {
    const root = mkdtempSync(join(tmpdir(), "bedrock-removal-"));
    const file = join(root, "providers.json");
    const config = {
      default: selected,
      providers: [
        legacy,
        {
          name: "local",
          type: "ollama",
          models: legacy.models,
          defaultModel: legacy.defaultModel,
        },
      ],
    };
    const fetch = jest
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => {
        throw new Error("Unexpected network request");
      });
    try {
      writeFileSync(file, JSON.stringify(config));
      expect(() => validateProvidersConfig(config)).toThrow(migration);
      expect(() => loadProvidersConfig(file)).toThrow(migration);
      await expect(loadProvidersConfigAsync(file)).rejects.toThrow(migration);
      expect(fetch).not.toHaveBeenCalled();
    } finally {
      fetch.mockRestore();
      rmSync(root, { recursive: true, force: true });
    }
  },
);
