import { scoreRisk } from "@/lib/riskEngine";

const MAX_BODY_BYTES = 16 * 1024;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function jsonResponse(body: Record<string, unknown>, status = 200) {
  const response = Response.json(body, { status });
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("X-Content-Type-Options", "nosniff");
  return response;
}

export async function POST(request: Request) {
  const contentLength = Number(request.headers.get("content-length") ?? 0);
  if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
    return jsonResponse({ error: "Request body is too large." }, 413);
  }

  const raw = await request.text();
  if (new TextEncoder().encode(raw).byteLength > MAX_BODY_BYTES) {
    return jsonResponse({ error: "Request body is too large." }, 413);
  }

  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    return jsonResponse({ error: "Request body must be valid JSON." }, 400);
  }
  if (!isRecord(value)) {
    return jsonResponse({ error: "Request body must be a JSON object." }, 400);
  }
  if (
    typeof value.entityType !== "string" ||
    (value.orgProfile !== undefined && typeof value.orgProfile !== "string") ||
    (value.isBusinessAssociate !== undefined &&
      typeof value.isBusinessAssociate !== "boolean") ||
    typeof value.breachType !== "string" ||
    !Array.isArray(value.location) ||
    value.location.length === 0 ||
    value.location.some((item) => typeof item !== "string")
  ) {
    return jsonResponse({ error: "Invalid risk assessment data." }, 400);
  }

  try {
    const prediction = scoreRisk({
      entityType: value.entityType,
      orgProfile: value.orgProfile,
      isBusinessAssociate: value.isBusinessAssociate ?? false,
      breachType: value.breachType,
      locations: value.location as string[],
    });
    return jsonResponse({
      prediction,
      disclaimer:
        "Decision support only. This result is not legal advice or a HIPAA compliance determination.",
    });
  } catch (error) {
    return jsonResponse(
      { error: error instanceof Error ? error.message : "Invalid request." },
      400,
    );
  }
}
