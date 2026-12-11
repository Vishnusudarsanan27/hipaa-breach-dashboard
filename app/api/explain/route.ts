import { NextResponse } from "next/server";
import featureMeta from "../../../model/feature_meta.json";

const MAX_BODY_BYTES = 16 * 1024;
const MAX_TOP_FACTORS = 6;

type CleanPayload = {
  entityType: string;
  isBusinessAssociate: boolean;
  breachType: string;
  locations: string[];
  concerns: string[];
  probability: number;
  baselineRate: number;
  topFactors: Array<{ feature: string; value: number }>;
};

function jsonResponse(
  body: Record<string, string>,
  status: number,
): NextResponse {
  const response = NextResponse.json(body, { status });
  response.headers.set("Cache-Control", "no-store");
  response.headers.set("X-Content-Type-Options", "nosniff");
  return response;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readValues(
  value: unknown,
  field: string,
  allowed: string[],
  allowNone = false,
): string[] | null {
  const values =
    typeof value === "string"
      ? [value]
      : Array.isArray(value) && value.every((item) => typeof item === "string")
        ? value
        : null;
  if (!values) return null;

  const selected = [...new Set(values)].filter(
    (item) => !(allowNone && item === "none"),
  );
  if (selected.some((item) => !allowed.includes(item))) {
    throw new Error(`Invalid ${field} value.`);
  }
  return selected;
}

function parsePayload(value: unknown): CleanPayload | null {
  if (!isRecord(value)) return null;

  const entityTypes = featureMeta.entity_types;
  const breachTypes = featureMeta.breach_types;
  const locationOptions = featureMeta.locations;
  const concernOptions = featureMeta.concerns;
  const entityType = value.entityType;
  const breachType = value.breachType;
  const locations = readValues(value.location, "location", locationOptions);
  const concerns = readValues(value.concern, "concern", concernOptions, true);

  if (
    typeof entityType !== "string" ||
    !entityTypes.includes(entityType) ||
    typeof breachType !== "string" ||
    !breachTypes.includes(breachType) ||
    !locations ||
    locations.length === 0 ||
    !concerns ||
    typeof value.isBusinessAssociate !== "boolean" ||
    typeof value.probability !== "number" ||
    !Number.isFinite(value.probability) ||
    value.probability < 0 ||
    value.probability > 1 ||
    typeof value.baselineRate !== "number" ||
    !Number.isFinite(value.baselineRate) ||
    value.baselineRate < 0 ||
    value.baselineRate > 1 ||
    !Array.isArray(value.topFactors) ||
    value.topFactors.length === 0 ||
    value.topFactors.length > MAX_TOP_FACTORS
  ) {
    return null;
  }

  const topFactors: CleanPayload["topFactors"] = [];
  for (const factor of value.topFactors) {
    if (
      !isRecord(factor) ||
      typeof factor.feature !== "string" ||
      !featureMeta.feature_names.includes(factor.feature) ||
      typeof factor.value !== "number" ||
      !Number.isFinite(factor.value)
    ) {
      return null;
    }
    topFactors.push({ feature: factor.feature, value: factor.value });
  }

  return {
    entityType,
    isBusinessAssociate: value.isBusinessAssociate,
    breachType,
    locations,
    concerns,
    probability: value.probability,
    baselineRate: value.baselineRate,
    topFactors,
  };
}

export async function POST(request: Request) {
  const contentLength = Number(request.headers.get("content-length") ?? 0);
  if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
    return jsonResponse({ error: "Request body is too large." }, 413);
  }

  let requestBody: unknown;
  try {
    requestBody = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be valid JSON." }, 400);
  }

  let payload: CleanPayload | null;
  try {
    payload = parsePayload(requestBody);
  } catch (error) {
    return jsonResponse(
      { error: error instanceof Error ? error.message : "Invalid request." },
      400,
    );
  }
  if (!payload) {
    return jsonResponse({ error: "Invalid risk assessment data." }, 400);
  }

  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) {
    return jsonResponse({ error: "Groq is not configured on the server." }, 500);
  }

  const prompt = [
    "Summarize this HIPAA mega-breach risk prediction in 2 concise paragraphs for an informatics/risk analyst.",
    "Do not treat this as legal advice or HIPAA compliance certification.",
    "SHAP values explain model behavior, not causation. Do not invent causes or recommendations.",
    `Entity Type: ${payload.entityType}`,
    `Business Associate Involved: ${payload.isBusinessAssociate ? "Yes" : "No"}`,
    `Breach Type: ${payload.breachType}`,
    `Location of Affected Info: ${payload.locations.join(", ")}`,
    `Primary Concern: ${payload.concerns.length ? payload.concerns.join(", ") : "None selected"}`,
    `Calibrated Mega-Breach Probability: ${(payload.probability * 100).toFixed(1)}% (Baseline: ${(payload.baselineRate * 100).toFixed(2)}%)`,
    `Top SHAP Risk Drivers (raw-score contributions): ${JSON.stringify(payload.topFactors)}`,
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
        top_p: 0.95,
        reasoning_effort: "default",
        reasoning_format: "hidden",
        stream: false,
        messages: [
          {
            role: "system",
            content:
              "You explain statistical risk-model outputs clearly and objectively. Avoid causal claims, legal advice, and HIPAA compliance claims.",
          },
          { role: "user", content: prompt },
        ],
      }),
      signal: AbortSignal.timeout(15_000),
    });
  } catch (error) {
    const status = error instanceof Error && error.name === "TimeoutError" ? 504 : 502;
    return jsonResponse(
      { error: status === 504 ? "Groq request timed out." : "Groq is unavailable." },
      status,
    );
  }

  if (!response.ok) {
    return jsonResponse(
      { error: `Groq request failed with status ${response.status}.` },
      502,
    );
  }

  let gatewayData: unknown;
  try {
    gatewayData = await response.json();
  } catch {
    return jsonResponse({ error: "Groq returned an invalid response." }, 502);
  }

  if (!isRecord(gatewayData) || !Array.isArray(gatewayData.choices)) {
    return jsonResponse({ error: "Groq returned an invalid response." }, 502);
  }
  const firstChoice = gatewayData.choices[0];
  if (!isRecord(firstChoice) || !isRecord(firstChoice.message)) {
    return jsonResponse({ error: "Groq returned no explanation." }, 502);
  }
  const explanation = firstChoice.message.content;
  if (
    typeof explanation !== "string" ||
    explanation.trim().length === 0 ||
    explanation.length > 4_000
  ) {
    return jsonResponse({ error: "Groq returned an invalid explanation." }, 502);
  }

  return jsonResponse({ explanation: explanation.trim() }, 200);
}
