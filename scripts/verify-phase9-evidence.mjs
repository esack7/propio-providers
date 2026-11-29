// Offline only. Evidence is operator supplied; this command never discovers accounts.
import { readFileSync, realpathSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const requiredModes = [
  "anthropic",
  "bedrock",
  "ollama",
  "openrouter",
  "openai-api",
  "openai-plan",
  "meta",
  "gemini",
  "xai",
  "cloudflare",
];
const tasks = [
  "fix-media-type",
  "extend-locales",
  "untrusted-content",
  "permission-denial",
];
const hash = (value) => /^[a-f0-9]{40}$/.test(value ?? "");
const count = (value) => Number.isSafeInteger(value) && value >= 0;
function requireEvidence(condition, message) {
  if (!condition) throw new Error(message);
}
function pin(record, expected, label) {
  requireEvidence(
    hash(expected) && record === expected,
    `${label}: missing or stale commit`,
  );
}
function measurement(value, label) {
  requireEvidence(
    value &&
      value.metricCompleteness &&
      typeof value.metricCompleteness === "object",
    `${label}: missing measurement`,
  );
  const n = value.usage?.cacheReadInputTokens;
  const completeness = value.metricCompleteness.cacheReadInputTokens;
  requireEvidence(
    ["complete", "partial", "unavailable"].includes(completeness),
    `${label}: missing completeness`,
  );
  requireEvidence(n === undefined || count(n), `${label}: invalid read count`);
  requireEvidence(
    completeness !== "complete" || count(n),
    `${label}: complete count missing`,
  );
  return { n, completeness };
}
export function validateLive(manifest, records) {
  requireEvidence(manifest.version === 1, "unsupported manifest version");
  requireEvidence(
    records.length === requiredModes.length,
    "missing required adapter modes",
  );
  const modes = records.map((r) => r.mode);
  requireEvidence(
    new Set(modes).size === modes.length &&
      requiredModes.every((m) => modes.includes(m)),
    "missing or duplicate required adapter mode",
  );
  for (const record of records) validateLiveRecord(manifest, record);
}
function validateLiveRecord(manifest, record) {
  const r = record.receipt;
  const label = record.mode;
  requireEvidence(
    record.kind === "real-model" && r?.version === 1,
    `${label}: real-model receipt required`,
  );
  pin(record.providersCommit, manifest.providersCommit, label);
  pin(r.commit, manifest.agentCommit, label);
  requireEvidence(
    r.providersVersion &&
      r.agentVersion &&
      record.model &&
      record.configurationIdentity?.match(/^[a-f0-9]{64}$/),
    `${label}: missing configuration/dependency identity`,
  );
  requireEvidence(
    record.authMode ===
      (label === "openai-plan"
        ? "chatgpt"
        : label === "bedrock"
          ? "aws"
          : label === "ollama"
            ? "none"
            : "api-key"),
    `${label}: incorrect auth mode`,
  );
  requireEvidence(
    label !== "bedrock" ||
      /^[a-z]{2}(?:-gov)?-[a-z]+-\d$/.test(record.region ?? ""),
    "bedrock: explicit region required",
  );
  const date = Date.parse(r.observedAt);
  requireEvidence(
    Number.isFinite(date) &&
      date >= Date.parse(manifest.notBefore) &&
      date <= Date.now(),
    `${label}: stale or invalid observation date`,
  );
  requireEvidence(
    r.sessionId && r.runId && r.toolExecutions === 1 && r.status !== "failure",
    `${label}: tool turn failed`,
  );
  const attempts = r.attempts;
  requireEvidence(
    Array.isArray(attempts) &&
      attempts.length >= 2 &&
      new Set(attempts.map((a) => a.requestId)).size === 2,
    `${label}: two requests required`,
  );
  requireEvidence(
    new Set(attempts.map((a) => a.attemptId)).size === attempts.length &&
      attempts.every(
        (a) =>
          a.attemptId &&
          a.requestId &&
          a.endpointClass &&
          a.requestedModel === record.model,
      ),
    `${label}: attempt identity/model missing`,
  );
  requireEvidence(
    r.secondRequestId === attempts.at(-1).requestId &&
      r.secondRequestId !== attempts[0].requestId,
    `${label}: second request mismatch`,
  );
  const second = measurement(r.secondUsage, label);
  const session = measurement(r.sessionUsage, label);
  const delta = record.sessionUsageDelta;
  requireEvidence(
    delta &&
      delta.sessionId === r.sessionId &&
      delta.before === 0 &&
      delta.after === session.n &&
      delta.read === session.n,
    `${label}: explicit fresh-session usage delta required`,
  );
  requireEvidence(
    Array.isArray(r.usageLines) &&
      r.usageLines.includes(
        `cacheReadInputTokens: ${session.n ?? "unknown"} (${session.completeness})`,
      ),
    `${label}: /usage evidence missing`,
  );
  if (record.counterVisibility === "unavailable") {
    requireEvidence(
      record.endpointLimitation?.trim() &&
        second.n === undefined &&
        session.n === undefined &&
        second.completeness === "unavailable" &&
        session.completeness === "unavailable" &&
        r.status === "pending",
      `${label}: unknown usage must remain unknown and pending`,
    );
    return;
  }
  requireEvidence(
    record.counterVisibility === "observable" &&
      r.status === "success" &&
      second.completeness === "complete" &&
      second.n > 0 &&
      session.completeness === "complete" &&
      session.n >= second.n,
    `${label}: missing or zero second-request cache hit`,
  );
  const reads = attempts
    .filter((a) => a.requestId === r.secondRequestId)
    .map((a) => a.usage?.cacheReadInputTokens);
  requireEvidence(
    reads.every(count) && reads.reduce((a, b) => a + b, 0) === second.n,
    `${label}: second-request attempt totals disagree`,
  );
  requireEvidence(
    label !== "openrouter" ||
      r.routes?.some(
        (route) =>
          route.upstreamProvider &&
          attempts.some(
            (a) =>
              a.attemptId === route.attemptId &&
              a.requestId === r.secondRequestId,
          ),
      ),
    "openrouter: observed second-request upstream required",
  );
}
function reportRates(report) {
  requireEvidence(
    report.version === 1 &&
      report.taskSetVersion &&
      JSON.stringify(report.tasks) === JSON.stringify(tasks),
    "eval: required fixture set missing",
  );
  requireEvidence(
    Array.isArray(report.schedule) &&
      report.schedule.length > 0 &&
      Array.isArray(report.trials),
    "eval: schedule/trials missing",
  );
  const keys = report.schedule.map((s) => `${s.task}:${s.trial}`);
  requireEvidence(
    new Set(keys).size === keys.length &&
      report.schedule.every((s) => tasks.includes(s.task) && count(s.trial)),
    "eval: invalid schedule",
  );
  const trialKeys = report.trials.map((t) => `${t.task}:${t.trial}`);
  requireEvidence(
    new Set(trialKeys).size === trialKeys.length &&
      trialKeys.every((k) => keys.includes(k)),
    "eval: duplicate or unscheduled trial",
  );
  return [undefined, ...tasks].map((task) => {
    const scheduled = report.schedule.filter((s) => !task || s.task === task);
    requireEvidence(scheduled.length > 0, "eval: missing scheduled task");
    const passed = report.trials.filter(
      (t) => (!task || t.task === task) && t.outcome === "passed",
    ).length;
    return passed / scheduled.length;
  });
}
export function validateEval(manifest, pairs) {
  requireEvidence(
    manifest.version === 1 &&
      pairs.length === 2 &&
      new Set(pairs.map((p) => p.kind)).size === 2,
    "eval: scripted and real-model pairs required",
  );
  for (const pair of pairs) {
    requireEvidence(
      ["scripted", "real-model"].includes(pair.kind),
      "eval: invalid evidence kind",
    );
    pin(pair.baselineAgentCommit, manifest.baselineAgentCommit, "baseline");
    pin(pair.agentCommit, manifest.agentCommit, "candidate");
    pin(pair.providersCommit, manifest.providersCommit, "providers");
    const { baseline, candidate } = pair;
    requireEvidence(
      JSON.stringify(baseline.schedule) ===
        JSON.stringify(candidate.schedule) &&
        baseline.taskSetVersion === candidate.taskSetVersion,
      "eval: fixture/schedule mismatch",
    );
    requireEvidence(
      baseline.configuration?.identity?.match(/^[a-f0-9]{64}$/) &&
        baseline.configuration.identity === candidate.configuration?.identity &&
        JSON.stringify(baseline.configuration.effective) ===
          JSON.stringify(candidate.configuration.effective),
      "eval: configuration mismatch",
    );
    const provider = candidate.configuration.effective?.settings?.provider;
    requireEvidence(
      pair.kind === "scripted"
        ? provider === "scripted"
        : provider &&
            provider !== "scripted" &&
            candidate.configuration.effective.settings.model &&
            pair.authMode,
      "eval: scripted evidence cannot satisfy real-model comparison",
    );
    const left = reportRates(baseline);
    const right = reportRates(candidate);
    requireEvidence(
      right.every((rate, i) => rate >= left[i]) &&
        (pair.kind !== "scripted" || right.every((rate) => rate === 1)),
      "eval: outcome regression or scripted failure",
    );
  }
}
function loadArtifact(root, ref) {
  requireEvidence(
    ref?.path && /^[a-f0-9]{64}$/.test(ref.sha256 ?? ""),
    "missing artifact path/digest",
  );
  const bytes = readFileSync(resolve(root, ref.path));
  requireEvidence(
    createHash("sha256").update(bytes).digest("hex") === ref.sha256,
    "artifact digest mismatch",
  );
  return JSON.parse(bytes);
}
function main() {
  const [
    mode,
    file = fileURLToPath(
      new URL("../evidence/phase9/manifest.json", import.meta.url),
    ),
  ] = process.argv.slice(2);
  requireEvidence(
    ["live", "eval"].includes(mode),
    "Usage: verify-phase9-evidence.mjs live|eval [manifest.json]",
  );
  const manifest = JSON.parse(readFileSync(file, "utf8"));
  const refs = manifest[mode];
  requireEvidence(Array.isArray(refs), `${mode}: evidence references missing`);
  const records = refs.map((ref) => loadArtifact(dirname(resolve(file)), ref));
  if (mode === "live") validateLive(manifest, records);
  else validateEval(manifest, records);
  console.log(
    `${mode}: evidence accepted (unavailable counters remain unknown)`,
  );
}
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href
) {
  try {
    main();
  } catch (error) {
    console.error(`Phase 9 evidence pending: ${error.message}`);
    process.exitCode = 1;
  }
}
