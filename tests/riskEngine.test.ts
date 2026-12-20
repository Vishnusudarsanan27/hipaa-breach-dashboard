import assert from "node:assert/strict";
import test from "node:test";
import { createRateLimiter } from "../src/lib/rateLimit.ts";
import {
  buildFeatureVector,
  formatFeatureLabel,
  modelMetadata,
  scoreRisk,
  sigmoid,
} from "../src/lib/riskEngine.ts";

test("model metadata satisfies basic label-scale invariants", () => {
  assert.equal(modelMetadata.threshold, 100000);
  assert.ok(
    modelMetadata.positive_rate > 0.03 && modelMetadata.positive_rate < 0.2,
    `Unexpected positive_rate: ${modelMetadata.positive_rate}`,
  );
  assert.ok(
    modelMetadata.baseline_rate > 0.03 && modelMetadata.baseline_rate < 0.25,
    `Unexpected baseline_rate: ${modelMetadata.baseline_rate}`,
  );
});

test("buildFeatureVector encodes categories, deduplicates locations, and computes interactions", () => {
  const vector = buildFeatureVector({
    entityType: "Healthcare Provider",
    breachType: "Hacking/IT Incident",
    locations: ["Network Server", "Email", "Network Server"],
  });

  const byName = Object.fromEntries(
    modelMetadata.feature_names.map((name, idx) => [name, vector[idx]]),
  );

  assert.equal(byName["entity_type=Healthcare Provider"], 1);
  assert.equal(byName["breach_type=Hacking/IT Incident"], 1);
  assert.equal(byName["location=Network Server"], 1);
  assert.equal(byName["location=Email"], 1);
  assert.equal(byName["n_locations"], 2);
  assert.equal(byName["interaction=hacking_x_healthcare_provider"], 1);
  assert.equal(byName["interaction=hacking_x_n_locations"], 2);
});

test("scoreRisk preserves exact additivity and valid probability bounds", () => {
  const prediction = scoreRisk({
    entityType: "Business Associate",
    breachType: "Hacking/IT Incident",
    locations: ["Network Server"],
  });

  const sumContributions = prediction.contributions.reduce(
    (sum, item) => sum + item.value,
    0,
  );
  assert.ok(
    Math.abs(prediction.base_value + sumContributions - prediction.raw_score) <
      1e-12,
  );
  assert.ok(
    Math.abs(
      sigmoid(prediction.raw_score) - prediction.calibrated_probability,
    ) < 1e-12,
  );
  assert.ok(
    prediction.calibrated_probability > 0 &&
      prediction.calibrated_probability < 1,
  );

  for (let i = 1; i < prediction.contributions.length; i += 1) {
    assert.ok(
      Math.abs(prediction.contributions[i - 1].value) >=
        Math.abs(prediction.contributions[i].value),
    );
  }
});

test("scoreRisk rejects invalid inputs", () => {
  assert.throws(() =>
    scoreRisk({
      entityType: "Not A Real Entity",
      breachType: "Hacking/IT Incident",
      locations: ["Network Server"],
    }),
  );
  assert.throws(() =>
    scoreRisk({
      entityType: "Healthcare Provider",
      breachType: "Hacking/IT Incident",
      locations: [],
    }),
  );
});

test("scoreRisk uses exact Linear-SHAP and returns calibrated conformal size intervals", () => {
  const prediction = scoreRisk({
    entityType: "Healthcare Provider",
    orgProfile: "Health System / Hospital",
    breachType: "Hacking/IT Incident",
    locations: ["Network Server"],
  });

  assert.equal(prediction.contribution_method, "linear-shap");
  assert.ok(prediction.size_interval !== null);
  const s = prediction.size_interval;
  assert.ok(s.lower_90 >= 500);
  assert.ok(s.lower_90 <= s.lower_80);
  assert.ok(s.lower_80 <= s.point_estimate);
  assert.ok(s.point_estimate <= s.upper_80);
  assert.ok(s.upper_80 <= s.upper_90);
});

test("formatFeatureLabel strips prefixes including interaction= and org_profile=", () => {
  assert.equal(
    formatFeatureLabel("interaction=hacking_x_healthcare_provider"),
    "Interaction: Hacking × Healthcare Provider",
  );
  assert.equal(
    formatFeatureLabel("org_profile=Health System / Hospital"),
    "Org profile: Health System / Hospital",
  );
  assert.equal(
    formatFeatureLabel("location=Network Server"),
    "Network Server",
  );
  assert.equal(formatFeatureLabel("n_locations"), "Locations selected");
});

test("createRateLimiter enforces per-key sliding window", () => {
  const limiter = createRateLimiter({ limit: 2, windowMs: 60_000 });
  assert.equal(limiter.check("1.2.3.4", 1_000).allowed, true);
  assert.equal(limiter.check("1.2.3.4", 2_000).allowed, true);
  const blocked = limiter.check("1.2.3.4", 3_000);
  assert.equal(blocked.allowed, false);
  assert.ok(blocked.retryAfterSeconds >= 57);
  assert.equal(limiter.check("5.6.7.8", 3_000).allowed, true);
  assert.equal(limiter.check("1.2.3.4", 62_000).allowed, true);
});
