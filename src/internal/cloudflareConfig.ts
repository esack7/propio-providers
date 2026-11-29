/** Validate an explicitly selected gateway without allowing header injection. */
export function validateCloudflareGatewayId(value: unknown): void {
  if (value === undefined) return;
  if (typeof value !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(value)) {
    throw new Error(
      "Cloudflare gatewayId must be 1–64 ASCII letters, digits, underscores or hyphens.",
    );
  }
}
