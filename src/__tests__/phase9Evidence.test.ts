import { spawnSync } from "node:child_process";
import { readFileSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

const commit = "a".repeat(40);
const manifest = {
  version: 1,
  providersCommit: commit,
  agentCommit: commit,
  baselineAgentCommit: "b".repeat(40),
  notBefore: "2026-01-01T00:00:00Z",
};
const modes = [
  "anthropic",
  "ollama",
  "openrouter",
  "openai-api",
  "openai-plan",
  "meta",
  "gemini",
  "xai",
  "cloudflare",
];
const measured = (n: number) => ({
  usage: { cacheReadInputTokens: n },
  metricCompleteness: { cacheReadInputTokens: "complete" },
});
function liveRecords() {
  return modes.map((mode) => ({
    mode,
    kind: "real-model",
    providersCommit: commit,
    model: "selected-model",
    configurationIdentity: "c".repeat(64),
    authMode:
      mode === "openai-plan"
        ? "chatgpt"
        : mode === "ollama"
          ? "none"
          : "api-key",
    counterVisibility: "observable",
    sessionUsageDelta: { sessionId: "s", before: 0, after: 12, read: 12 },
    receipt: {
      version: 1,
      commit,
      providersVersion: "0.7.0",
      agentVersion: "1.0.0",
      observedAt: "2026-11-29T00:00:00Z",
      sessionId: "s",
      runId: "r",
      toolExecutions: 1,
      status: "success",
      secondRequestId: "second",
      attempts: ["first", "second"].map((requestId, i) => ({
        requestId,
        attemptId: `a${i}`,
        endpointClass: "responses",
        requestedModel: "selected-model",
        usage: { cacheReadInputTokens: i ? 12 : 0 },
      })),
      routes: [{ attemptId: "a1", upstreamProvider: "Anthropic" }],
      secondUsage: measured(12),
      sessionUsage: measured(12),
      usageLines: ["cacheReadInputTokens: 12 (complete)"],
    },
  }));
}
function validate(mode: string, records: unknown, pins = manifest) {
  return spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      `
    import { validateLive, validateLiveNonBedrock, validateLiveBedrock, validateEval } from './scripts/verify-phase9-evidence.mjs';
    let text = ''; for await (const chunk of process.stdin) text += chunk;
    const { mode, records, manifest } = JSON.parse(text);
    ({ live: validateLive, 'live-non-bedrock': validateLiveNonBedrock, 'live-bedrock': validateLiveBedrock, eval: validateEval })[mode](manifest, records);
  `,
    ],
    {
      input: JSON.stringify({ mode, records, manifest: pins }),
      encoding: "utf8",
    },
  );
}
function rejected(mode: string, records: unknown, message: RegExp) {
  const result = validate(mode, records);
  expect(result.status).not.toBe(0);
  expect(result.stderr).toMatch(message);
}
test("requires all eight providers and separate plan mode", () => {
  expect(validate("live", liveRecords()).status).toBe(0);
  rejected("live", liveRecords().slice(1), /missing required/);
  const rows = liveRecords();
  rows[4] = rows[5];
  rejected("live", rows, /duplicate/);
});
test("rejects interleaved attempts even when their cache totals agree", () => {
  const rows = liveRecords();
  const receipt = rows[0].receipt;
  receipt.attempts.push(
    { ...receipt.attempts[0], attemptId: "first-retry" },
    {
      ...receipt.attempts[1],
      attemptId: "second-retry",
      usage: { cacheReadInputTokens: 0 },
    },
  );
  rejected("live", rows, /interleaved request attempts/);
});
test.each([
  [
    "stale commit",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].providersCommit = "d".repeat(40);
    },
    /stale commit/,
  ],
  [
    "zero hit",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].receipt.secondUsage = measured(0);
    },
    /zero second-request/,
  ],
  [
    "old observation",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].receipt.observedAt = "2020-01-01";
    },
    /stale or invalid/,
  ],
  [
    "missing auth",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].authMode = "";
    },
    /auth mode/,
  ],
  [
    "prefix only",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].receipt.toolExecutions = 0;
    },
    /tool turn/,
  ],
  [
    "wrong attempt",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].receipt.attempts[1].usage.cacheReadInputTokens = 0;
    },
    /totals disagree/,
  ],
  [
    "session totals omit first request",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].receipt.attempts[0].usage.cacheReadInputTokens = 5;
    },
    /session attempt totals disagree/,
  ],
  [
    "missing delta",
    (r: ReturnType<typeof liveRecords>) => {
      r[0].sessionUsageDelta.before = 1;
    },
    /usage delta/,
  ],
  [
    "missing upstream",
    (r: ReturnType<typeof liveRecords>) => {
      r.find((row) => row.mode === "openrouter")!.receipt.routes = [];
    },
    /upstream required/,
  ],
] as const)("rejects %s", (_name, mutate, message) => {
  const rows = liveRecords();
  mutate(rows);
  rejected("live", rows, message);
});
const taskNames = [
  "fix-media-type",
  "extend-locales",
  "untrusted-content",
  "permission-denial",
];
function evalPairs() {
  return ["scripted", "real-model"].map((kind) => {
    const report = {
      version: 1,
      taskSetVersion: 1,
      tasks: taskNames,
      configuration: {
        identity: "c".repeat(64),
        effective: {
          settings: {
            provider: kind === "scripted" ? "scripted" : "openai",
            default: "selected",
            providers:
              kind === "scripted"
                ? []
                : [
                    {
                      name: "selected",
                      type: "anthropic",
                      defaultModel: "claude-sonnet-5",
                      models: [
                        {
                          key: "claude-sonnet-5",
                          contextWindowTokens: 1000000,
                        },
                      ],
                    },
                  ],
          },
        },
      },
      schedule: taskNames.map((task, trial) => ({ task, trial })),
      trials: taskNames.map((task, trial) => ({
        task,
        trial,
        outcome: "passed",
      })),
    };
    return {
      kind,
      baselineAgentCommit: manifest.baselineAgentCommit,
      agentCommit: commit,
      providersCommit: commit,
      authMode: "api-key",
      baseline: structuredClone(report),
      candidate: structuredClone(report),
    };
  });
}
test("derives rates from scheduled trials and requires real and scripted comparisons", () => {
  expect(validate("eval", evalPairs()).status).toBe(0);
  rejected("eval", evalPairs().slice(0, 1), /pairs required/);
  const pairs = evalPairs();
  pairs[1].candidate.trials.pop();
  rejected("eval", pairs, /regression/);
});
test("rejects scripted masquerading as live and changed schedules/configurations", () => {
  const pairs = evalPairs();
  pairs[1].candidate.configuration.effective.settings.provider = "scripted";
  pairs[1].baseline = structuredClone(pairs[1].candidate);
  rejected("eval", pairs, /cannot satisfy real-model/);
  const changed = evalPairs();
  changed[1].candidate.schedule.pop();
  rejected("eval", changed, /schedule mismatch/);
  const config = evalPairs();
  config[1].candidate.configuration.identity = "d".repeat(64);
  rejected("eval", config, /configuration mismatch/);
});
test("rejects absent delta, schedule and configuration with evidence diagnostics", () => {
  const rows = JSON.parse(JSON.stringify(liveRecords()));
  delete rows[0].sessionUsageDelta;
  rejected("live", rows, /explicit fresh-session usage delta required/);

  const missingSchedule = JSON.parse(JSON.stringify(evalPairs()));
  delete missingSchedule[0].baseline.schedule;
  delete missingSchedule[0].candidate.schedule;
  rejected("eval", missingSchedule, /schedule\/trials missing/);

  const missingConfig = JSON.parse(JSON.stringify(evalPairs()));
  delete missingConfig[0].baseline.configuration;
  rejected("eval", missingConfig, /configuration mismatch/);
});
test("endpoint limitations preserve unknown rather than accepting a reported zero", () => {
  const rows = JSON.parse(JSON.stringify(liveRecords()));
  const row = rows.find((record: { mode: string }) => record.mode === "ollama");
  row.counterVisibility = "unavailable";
  row.endpointLimitation =
    "Ollama exposes evaluation counts, no cache-read counter";
  row.receipt.status = "pending";
  for (const attempt of row.receipt.attempts) delete attempt.usage;
  row.receipt.secondUsage = row.receipt.sessionUsage = {
    metricCompleteness: { cacheReadInputTokens: "unavailable" },
  };
  row.sessionUsageDelta = {
    sessionId: "s",
    before: 0,
    after: null,
    read: null,
  };
  row.receipt.usageLines = ["cacheReadInputTokens: unknown (unavailable)"];
  expect(validate("live", rows).status).toBe(0);
  delete row.sessionUsageDelta.after;
  rejected("live", rows, /explicit fresh-session usage delta required/);
  row.sessionUsageDelta.after = null;
  row.receipt.attempts[1].usage = { cacheReadInputTokens: 0 };
  rejected("live", rows, /unknown usage/);
  delete row.receipt.attempts[1].usage;
  row.receipt.secondUsage = {
    ...row.receipt.secondUsage,
    usage: { cacheReadInputTokens: 0 },
  };
  rejected("live", rows, /unknown usage/);
  row.receipt.secondUsage = structuredClone(row.receipt.sessionUsage);
  row.receipt.sessionUsage = {
    ...row.receipt.sessionUsage,
    usage: { cacheReadInputTokens: 0 },
  };
  row.sessionUsageDelta = { sessionId: "s", before: 0, after: 0, read: 0 };
  row.receipt.usageLines = ["cacheReadInputTokens: 0 (unavailable)"];
  rejected("live", rows, /unknown usage/);
});
test("prefix probe selects checkpoints from capabilities without claiming tool-turn acceptance", () => {
  const result = spawnSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      `
    import { runCacheProbe } from './scripts/cache-probe.mjs';
    for (const enabled of [true, false]) {
      const calls = []; const output = [];
      const provider = {
        getCapabilities: () => ({ features: { promptCaching: { controls: enabled ? ['cacheCheckpoint'] : [] } } }),
        async *streamChat(request) { calls.push(request); }
      };
      await runCacheProbe({ provider, model: 'fixture', prefixTokens: 1024,
        withProviderTracing: p => p, write: line => output.push(JSON.parse(line)) });
      if (calls.length !== 2 || calls.some(c => Boolean(c.cacheCheckpoint) !== enabled)) throw Error('checkpoint selection');
      if (calls[0].messages[0].content !== calls[1].messages[0].content) throw Error('prefix changed');
      if (output.some(r => !r.evidence.includes('acceptance pending'))) throw Error('false acceptance');
    }
  `,
    ],
    { encoding: "utf8" },
  );
  expect(result.stderr).toBe("");
  expect(result.status).toBe(0);
});

test("rejects unselected or unconfigured live report models", () => {
  for (const field of ["default", "providers"]) {
    const pairs = JSON.parse(JSON.stringify(evalPairs()));
    delete pairs[1].candidate.configuration.effective.settings[field];
    pairs[1].baseline = structuredClone(pairs[1].candidate);
    rejected("eval", pairs, /cannot satisfy real-model/);
  }
});

test("accepts the sanitized runReport live configuration shape", () => {
  const pairs = JSON.parse(JSON.stringify(evalPairs()));
  const configuration = JSON.parse(
    readFileSync(
      "src/__tests__/fixtures/phase9-live-configuration.json",
      "utf8",
    ),
  );
  pairs[1].baseline.configuration = structuredClone(configuration);
  pairs[1].candidate.configuration = structuredClone(configuration);
  expect(validate("eval", pairs).status).toBe(0);
});

test("eval auth matches the selected configuration and retired providers are rejected", () => {
  const pairs = JSON.parse(JSON.stringify(evalPairs()));
  pairs[1].authMode = "chatgpt";
  rejected("eval", pairs, /incorrect auth mode/);
  pairs[1].authMode = "aws";
  for (const report of [pairs[1].baseline, pairs[1].candidate]) {
    report.configuration.effective.settings.providers[0].type = "bedrock";
  }
  rejected("eval", pairs, /cannot satisfy real-model comparison/);
});

const scopedManifest = (scope: string) => ({
  ...manifest,
  scope,
  deferred: {
    bedrock: { slice: "bedrock-validation", reason: "AWS quota pending" },
  },
});
test.each(["non-bedrock"])(
  "scoped %s gate preserves receipt checks",
  (scope) => {
    const mode = `live-${scope}`;
    const pins = scopedManifest(scope);
    const rows = liveRecords().filter(
      (r) => (r.mode === "bedrock") === (scope === "bedrock"),
    );
    expect(validate(mode, rows, pins).status).toBe(0);
    expect(validate(mode, rows, manifest).stderr).toMatch(/scope required/);
    for (const invalid of [
      rows.slice(1),
      [...rows, rows[0]],
      [...rows, ...liveRecords()],
    ]) {
      expect(validate(mode, invalid, pins).status).not.toBe(0);
    }
    for (const mutate of [
      (r: typeof rows) => {
        r[0].providersCommit = "d".repeat(40);
      },
      (r: typeof rows) => {
        r[0].receipt.secondUsage = measured(0);
      },
      (r: typeof rows) => {
        r[0].receipt.toolExecutions = 0;
      },
      (r: typeof rows) => {
        r[0].receipt.attempts[1].usage.cacheReadInputTokens = 0;
      },
    ]) {
      const invalid = structuredClone(rows);
      mutate(invalid);
      expect(validate(mode, invalid, pins).status).not.toBe(0);
    }
  },
);
test("historical non-Bedrock deferral is mandatory; supported full gate accepts nine modes", () => {
  const rows = liveRecords();
  const pins = scopedManifest("non-bedrock");
  expect(validate("live", rows, pins).status).toBe(0);
  for (const deferred of [
    undefined,
    {},
    { bedrock: { slice: "other", reason: "pending" } },
    { bedrock: { slice: "bedrock-validation", reason: " " } },
    { ...pins.deferred, gemini: { slice: "other", reason: "pending" } },
  ]) {
    expect(
      validate("live-non-bedrock", rows, { ...pins, deferred }).stderr,
    ).toMatch(/named deferral/);
  }
});

test("scoped CLI loads digest-checked live references and describes its limited acceptance", () => {
  const root = mkdtempSync(join(tmpdir(), "phase9-scope-"));
  try {
    const rows = liveRecords();
    const live = rows.map((row, i) => {
      const bytes = JSON.stringify(row);
      const path = `${i}.json`;
      writeFileSync(join(root, path), bytes);
      return { path, sha256: createHash("sha256").update(bytes).digest("hex") };
    });
    const file = join(root, "manifest.json");
    writeFileSync(
      file,
      JSON.stringify({ ...scopedManifest("non-bedrock"), live }),
    );
    const run = (mode: string) =>
      spawnSync(
        process.execPath,
        ["scripts/verify-phase9-evidence.mjs", mode, file],
        { encoding: "utf8" },
      );
    const accepted = run("live-non-bedrock");
    expect(accepted.status).toBe(0);
    expect(accepted.stdout).toMatch(
      /nine non-Bedrock modes accepted; Bedrock remains deferred/,
    );
    expect(run("live").status).toBe(0);
    writeFileSync(join(root, live[0].path), "{}");
    expect(run("live-non-bedrock").stderr).toMatch(/artifact digest mismatch/);
    expect(run("live").stderr).toMatch(/artifact digest mismatch/);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test("retired Bedrock-only gate fails actionably", () => {
  const cli = spawnSync(
    process.execPath,
    [
      "scripts/verify-phase9-evidence.mjs",
      "live-bedrock",
      "/nonexistent/manifest.json",
    ],
    { encoding: "utf8" },
  );
  expect(cli.status).not.toBe(0);
  expect(cli.stderr).toMatch(/removed.*retired/);
  expect(cli.stderr).not.toMatch(/ENOENT/);
  expect(validate("live-bedrock", [], manifest).stderr).toMatch(
    /removed.*retired/,
  );
});
test("supported gate rejects retired and unknown modes", () => {
  for (const mode of ["bedrock", "unsupported"]) {
    const rows = liveRecords();
    rows[0].mode = mode;
    rejected("live", rows, /unsupported adapter modes/);
    rejected(
      "live",
      [...liveRecords(), { ...rows[0], mode }],
      /unsupported adapter modes/,
    );
  }
});
