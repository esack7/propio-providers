// Offline only. Evidence is operator supplied; this command never discovers accounts.
import { readFileSync, realpathSync } from "node:fs";
import { createHash } from "node:crypto";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const requiredModes = [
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
// Immutable mode set for earlier scoped acceptance records.
const historicalNonBedrockModes = [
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
  return readMeasurement(value, label);
}
function readMeasurement(value, label) {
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
  validateLiveModes(manifest, records, requiredModes);
}
/** Historical acceptance only: retain the original scoped manifest contract. */
export function validateLiveNonBedrock(manifest, records) {
  requireEvidence(
    manifest.scope === "non-bedrock",
    "non-bedrock scope required",
  );
  validateBedrockDeferral(manifest.deferred);
  validateLiveModes(manifest, records, historicalNonBedrockModes);
}
function validateBedrockDeferral(deferred) {
  const message =
    "bedrock-validation named deferral and nonempty reason required";
  requireEvidence(deferred && Object.keys(deferred).length === 1, message);
  requireEvidence(deferred.bedrock?.slice === "bedrock-validation", message);
  const reason = deferred.bedrock.reason;
  requireEvidence(typeof reason === "string" && reason.trim(), message);
}
export function validateLiveBedrock() {
  throw new Error(
    "Bedrock support was removed; live-bedrock is retired. Use live for the nine supported modes. Future reintroduction requires separate acceptance.",
  );
}
function validateLiveModes(manifest, records, expectedModes) {
  requireEvidence(manifest.version === 1, "unsupported manifest version");
  const unsupportedModes = records.filter(
    (record) => !expectedModes.includes(record.mode),
  );
  requireEvidence(
    unsupportedModes.length === 0,
    `unsupported adapter modes: ${unsupportedModes.map((record) => record.mode).join(", ")}`,
  );
  requireEvidence(
    records.length === expectedModes.length,
    `missing required adapter modes: ${expectedModes.filter((mode) => !records.some((record) => record.mode === mode)).join(", ")}`,
  );
  const modes = records.map((r) => r.mode);
  requireEvidence(
    new Set(modes).size === modes.length &&
      expectedModes.every((m) => modes.includes(m)),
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
  validateLiveIdentity(manifest, record, r, label);
  validateLiveAuth(record, label);
  validateLiveDate(manifest, r, label);
  validateLiveAttempts(record, r, label);
  validateLiveUsage(record, r, label);
}
function validateLiveIdentity(manifest, record, r, label) {
  pin(record.providersCommit, manifest.providersCommit, label);
  pin(r.commit, manifest.agentCommit, label);
  requireEvidence(
    r.providersVersion &&
      r.agentVersion &&
      record.model &&
      record.configurationIdentity?.match(/^[a-f0-9]{64}$/),
    `${label}: missing configuration/dependency identity`,
  );
}
function validateLiveAuth(record, label) {
  requireEvidence(
    record.authMode ===
      ({ "openai-plan": "chatgpt", ollama: "none" }[label] ?? "api-key"),
    `${label}: incorrect auth mode`,
  );
}
function validateLiveDate(manifest, r, label) {
  const date = Date.parse(r.observedAt);
  requireEvidence(
    Number.isFinite(date) &&
      date >= Date.parse(manifest.notBefore) &&
      date <= Date.now(),
    `${label}: stale or invalid observation date`,
  );
}
function validateLiveAttempts(record, r, label) {
  requireEvidence(
    r.sessionId && r.runId && r.toolExecutions === 1 && r.status !== "failure",
    `${label}: tool turn failed`,
  );
  validateRequestPair(record, r, label);
}
function validateRequestPair(record, r, label) {
  const attempts = r.attempts;
  requireEvidence(
    Array.isArray(attempts) &&
      attempts.length >= 2 &&
      new Set(attempts.map((a) => a.requestId)).size === 2,
    `${label}: two requests required`,
  );
  validateAttemptIdentities(attempts, record, label);
  const secondStart = attempts.findIndex(
    (attempt) => attempt.requestId !== attempts[0].requestId,
  );
  requireEvidence(
    attempts
      .slice(secondStart)
      .every((attempt) => attempt.requestId === r.secondRequestId),
    `${label}: interleaved request attempts`,
  );
  requireEvidence(
    r.secondRequestId === attempts.at(-1).requestId &&
      r.secondRequestId !== attempts[0].requestId,
    `${label}: second request mismatch`,
  );
}
function validateAttemptIdentities(attempts, record, label) {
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
}
function validateLiveUsage(record, r, label) {
  const second = measurement(r.secondUsage, label);
  const session = measurement(r.sessionUsage, label);
  validateSessionDelta(record.sessionUsageDelta, r, session, label);
  validateUsageLines(r, session, label);
  if (record.counterVisibility === "unavailable") {
    validateUnknownUsage(record, r, second, session, label);
    return;
  }
  validateCacheHit(record, r, second, session, label);
  validateAttemptReads(r, second, label);
  validateSessionReads(r, session, label);
  validateUpstream(record, r);
}
function validateSessionReads(r, session, label) {
  const reads = r.attempts.map((a) => a.usage?.cacheReadInputTokens);
  requireEvidence(
    reads.every(count) && reads.reduce((a, b) => a + b, 0) === session.n,
    `${label}: session attempt totals disagree`,
  );
}
function validateSessionDelta(delta, r, session, label) {
  requireEvidence(
    delta,
    `${label}: explicit fresh-session usage delta required`,
  );
  requireEvidence(
    [
      delta.sessionId === r.sessionId,
      delta.before === 0,
      delta.after === (session.n ?? null),
      delta.read === (session.n ?? null),
    ].every(Boolean),
    `${label}: explicit fresh-session usage delta required`,
  );
}
function validateUsageLines(r, session, label) {
  requireEvidence(
    Array.isArray(r.usageLines) &&
      r.usageLines.includes(
        `cacheReadInputTokens: ${session.n ?? "unknown"} (${session.completeness})`,
      ),
    `${label}: /usage evidence missing`,
  );
}
function validateUnknownUsage(record, r, second, session, label) {
  requireEvidence(
    [
      record.endpointLimitation?.trim(),
      second.n === undefined,
      session.n === undefined,
      second.completeness === "unavailable",
      session.completeness === "unavailable",
      r.status === "pending",
      r.attempts.every((a) => a.usage?.cacheReadInputTokens === undefined),
    ].every(Boolean),
    `${label}: unknown usage must remain unknown and pending`,
  );
}
function validateCacheHit(record, r, second, session, label) {
  requireEvidence(
    [
      record.counterVisibility === "observable",
      r.status === "success",
      second.completeness === "complete",
      second.n > 0,
      session.completeness === "complete",
      session.n >= second.n,
    ].every(Boolean),
    `${label}: missing or zero second-request cache hit`,
  );
}
function validateAttemptReads(r, second, label) {
  const reads = r.attempts
    .filter((a) => a.requestId === r.secondRequestId)
    .map((a) => a.usage?.cacheReadInputTokens);
  requireEvidence(
    reads.every(count) && reads.reduce((a, b) => a + b, 0) === second.n,
    `${label}: second-request attempt totals disagree`,
  );
}
function validateUpstream(record, r) {
  requireEvidence(
    record.mode !== "openrouter" ||
      r.routes?.some(
        (route) =>
          route.upstreamProvider &&
          r.attempts.some(
            (a) =>
              a.attemptId === route.attemptId &&
              a.requestId === r.secondRequestId,
          ),
      ),
    "openrouter: observed second-request upstream required",
  );
}
function validateReportShape(report) {
  requireEvidence(
    [
      report.version === 1,
      report.taskSetVersion,
      JSON.stringify(report.tasks) === JSON.stringify(tasks),
    ].every(Boolean),
    "eval: required fixture set missing",
  );
  requireEvidence(
    [
      Array.isArray(report.schedule),
      report.schedule?.length > 0,
      Array.isArray(report.trials),
    ].every(Boolean),
    "eval: schedule/trials missing",
  );
}
function validateSchedule(report) {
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
}
function reportRates(report) {
  validateReportShape(report);
  validateSchedule(report);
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
  for (const pair of pairs) validateEvalPair(manifest, pair);
}
function validateEvalPair(manifest, pair) {
  requireEvidence(
    ["scripted", "real-model"].includes(pair.kind),
    "eval: invalid evidence kind",
  );
  pin(pair.baselineAgentCommit, manifest.baselineAgentCommit, "baseline");
  pin(pair.agentCommit, manifest.agentCommit, "candidate");
  pin(pair.providersCommit, manifest.providersCommit, "providers");
  validateEvalConfiguration(pair);
  validateEvalKind(pair);
  if (pair.kind === "real-model") validateEvalAuth(pair);
  compareRates(pair);
}
function validateEvalConfiguration(pair) {
  const { baseline, candidate } = pair;
  requireEvidence(
    JSON.stringify(baseline.schedule) === JSON.stringify(candidate.schedule) &&
      baseline.taskSetVersion === candidate.taskSetVersion,
    "eval: fixture/schedule mismatch",
  );
  validateConfigurationIdentity(
    baseline.configuration ?? {},
    candidate.configuration ?? {},
  );
}
function validateConfigurationIdentity(baseline, candidate) {
  requireEvidence(
    [
      /^[a-f0-9]{64}$/.test(baseline.identity ?? ""),
      baseline.identity === candidate.identity,
      JSON.stringify(baseline.effective) ===
        JSON.stringify(candidate.effective),
    ].every(Boolean),
    "eval: configuration mismatch",
  );
}
function validateEvalKind(pair) {
  const settings = pair.candidate.configuration.effective?.settings;
  const provider = settings?.provider;
  const message =
    "eval: scripted evidence cannot satisfy real-model comparison";
  if (pair.kind === "scripted") {
    requireEvidence(provider === "scripted", message);
    return;
  }
  requireEvidence(
    [provider !== "scripted", selectedLiveModel(settings), pair.authMode].every(
      Boolean,
    ),
    message,
  );
}
function validateEvalAuth(pair) {
  const provider = selectedProvider(
    pair.candidate.configuration.effective.settings,
  );
  const mode =
    provider.type === "openai"
      ? provider.auth?.mode === "chatgpt"
        ? "openai-plan"
        : "openai-api"
      : provider.type;
  validateLiveAuth({ authMode: pair.authMode }, mode);
}
function selectedLiveModel(settings) {
  if (!Array.isArray(settings?.providers)) return false;
  const provider = selectedProvider(settings);
  if (!provider) return false;
  return eligibleEvalProvider(provider);
}
function eligibleEvalProvider(provider) {
  const type = provider.type === "openai" ? "openai-api" : provider.type;
  if (!requiredModes.includes(type)) return false;
  if (typeof provider.defaultModel !== "string") return false;
  return hasConfiguredModel(provider);
}
function selectedProvider(settings) {
  const selected = settings.providers.filter(
    (provider) => provider.name === settings.default,
  );
  if (selected.length !== 1) return undefined;
  return selected[0];
}
function hasConfiguredModel(provider) {
  if (!Array.isArray(provider.models)) return false;
  return provider.models.some((model) => model.key === provider.defaultModel);
}

function compareRates(pair) {
  const left = reportRates(pair.baseline);
  const right = reportRates(pair.candidate);
  requireEvidence(
    right.every((rate, i) => rate >= left[i]) &&
      (pair.kind !== "scripted" || right.every((rate) => rate === 1)),
    "eval: outcome regression or scripted failure",
  );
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
const evidenceValidators = {
  live: validateLive,
  "live-non-bedrock": validateLiveNonBedrock,
  "live-bedrock": validateLiveBedrock,
  eval: validateEval,
};
function main() {
  const [
    mode,
    file = fileURLToPath(
      new URL("../evidence/phase9/manifest.json", import.meta.url),
    ),
  ] = process.argv.slice(2);
  requireEvidence(
    Object.hasOwn(evidenceValidators, mode),
    "Usage: verify-phase9-evidence.mjs live|live-non-bedrock|live-bedrock|eval [manifest.json]",
  );
  if (mode === "live-bedrock") validateLiveBedrock();
  const manifest = JSON.parse(readFileSync(file, "utf8"));
  const refs = manifest[mode === "eval" ? "eval" : "live"];
  requireEvidence(Array.isArray(refs), `${mode}: evidence references missing`);
  const records = refs.map((ref) => loadArtifact(dirname(resolve(file)), ref));
  evidenceValidators[mode](manifest, records);
  console.log(
    mode === "live-non-bedrock"
      ? "nine non-Bedrock modes accepted; Bedrock remains deferred (whole spec pending)"
      : `${mode}: evidence accepted (unavailable counters remain unknown)`,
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
