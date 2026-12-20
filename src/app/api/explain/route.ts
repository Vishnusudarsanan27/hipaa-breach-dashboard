import { createRateLimiter, getClientIp } from "@/lib/rateLimit";
import { scoreRisk } from "@/lib/riskEngine";

const MAX_BODY_BYTES = 16 * 1024;
const explainLimiter = createRateLimiter({
  limit: 10,
  windowMs: 60_000,
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function jsonResponse(body: Record<string, unknown>, status = 200) {
  const response = Response.json(body, { status });
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("X-Content-Type-Options", "nosniff");
  return response;
}

function readInput(value: unknown) {
  if (!isRecord(value)) throw new Error("Request body must be a JSON object.");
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
    throw new Error("Invalid risk assessment data.");
  }
  return {
    entityType: value.entityType,
    orgProfile: value.orgProfile,
    isBusinessAssociate: value.isBusinessAssociate ?? false,
    breachType: value.breachType,
    locations: value.location as string[],
  };
}

export async function POST(request: Request) {
  const rate = explainLimiter.check(getClientIp(request));
  if (!rate.allowed) {
    const res = jsonResponse(
      { error: "Too many summary requests. Please wait a minute and try again." },
      429,
    );
    res.headers.set("Retry-After", String(rate.retryAfterSeconds));
    return res;
  }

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

  let parsedInput;
  let prediction;
  try {
    parsedInput = readInput(value);
    prediction = scoreRisk(parsedInput);
  } catch (error) {
    return jsonResponse(
      { error: error instanceof Error ? error.message : "Invalid request." },
      400,
    );
  }

  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) {
    return jsonResponse({ error: "Groq is not configured on the server." }, 500);
  }

  const contributionLabel =
    prediction.contribution_method === "linear-shap"
      ? "Linear-SHAP"
      : "Additive log-odds";

  const prompt = [
    "Summarize this L2 logistic-regression risk prediction in 2 concise paragraphs for an informatics/risk analyst.",
    "Do not treat this as legal advice or HIPAA compliance certification.",
    `${contributionLabel} values explain model behavior, not causation.`,
    `Entity Type: ${parsedInput.entityType}`,
    `Organization Profile: ${parsedInput.orgProfile ?? "Other / Unspecified"}`,
    `Business Associate Involved: ${parsedInput.isBusinessAssociate ? "Yes" : "No"}`,
    `Breach Type: ${parsedInput.breachType}`,
    `Locations: ${parsedInput.locations.join(", ")}`,
    `Log-odds: ${prediction.log_odds.toFixed(3)}`,
    `Mega-breach probability: ${(prediction.calibrated_probability * 100).toFixed(1)}%`,
    ...(prediction.size_interval
      ? [
          `Conformal 80% size interval: ${prediction.size_interval.lower_80.toLocaleString("en-US")} to ${prediction.size_interval.upper_80.toLocaleString("en-US")} individuals (median ${prediction.size_interval.point_estimate.toLocaleString("en-US")})`,
        ]
      : []),
    `Top factors: ${JSON.stringify(prediction.contributions.slice(0, 6))}`,
  ].join("\n");

  let response: Response;
  try {
    response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: "qwen/qwen3.8-27b",
        temperature: 0.6,
        max_completion_tokens: 2048,
        stream: false,
        messages: [
          {
            role: "system",
            content:
              "Explain statistical model outputs objectively. Avoid causal claims, legal advice, and HIPAA compliance claims.",
          },
          { role: "user", content: prompt },
        ],
      }),
      signal: AbortSignal.timeout(15_000),
    });
  } catch (error) {
    const timedOut = error instanceof Error && error.name === "TimeoutError";
    return jsonResponse(
      { error: timedOut ? "Groq request timed out." : "Groq is unavailable." },
      timedOut ? 504 : 502,
    );
  }

  if (!response.ok) {
    return jsonResponse({ error: "Groq request failed." }, 502);
  }
  const gatewayData = await response.json();
  if (!isRecord(gatewayData) || !Array.isArray(gatewayData.choices)) {
    return jsonResponse({ error: "Groq returned an invalid response." }, 502);
  }
  const choice = gatewayData.choices[0];
  if (!isRecord(choice) || !isRecord(choice.message)) {
    return jsonResponse({ error: "Groq returned no explanation." }, 502);
  }
  const explanation = choice.message.content;
  if (
    typeof explanation !== "string" ||
    !explanation.trim() ||
    explanation.length > 4_000
  ) {
    return jsonResponse({ error: "Groq returned an invalid explanation." }, 502);
  }
  return jsonResponse({ explanation: explanation.trim() });
}
