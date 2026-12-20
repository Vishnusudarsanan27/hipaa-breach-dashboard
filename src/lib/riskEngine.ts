import breachModel from "../data/breach_risk_model.json" with { type: "json" };

export type RiskInput = {
  entityType: string;
  isBusinessAssociate?: boolean;
  breachType: string;
  locations: string[];
  orgProfile?: string;
};

export type RiskContribution = {
  feature: string;
  value: number;
};

export type ContributionMethod = "linear-shap" | "linear-terms";

export type SizeInterval = {
  point_estimate: number;
  lower_80: number;
  upper_80: number;
  lower_90: number;
  upper_90: number;
  empirical_coverage_80: number;
  empirical_coverage_90: number;
};

export type RiskPrediction = {
  calibrated_probability: number;
  baseline_rate: number;
  raw_score: number;
  log_odds: number;
  base_value: number;
  contribution_method: ContributionMethod;
  contributions: RiskContribution[];
  size_interval: SizeInterval | null;
};

type ConformalSizeModel = {
  intercept: number;
  coefficients: Record<string, number>;
  q80_log10: number;
  q90_log10: number;
  min_individuals: number;
  empirical_coverage_80_holdout: number;
  empirical_coverage_90_holdout: number;
};

const modelRecord = breachModel as typeof breachModel & {
  feature_means?: Record<string, number>;
  org_profiles?: string[];
  conformal_size_model?: ConformalSizeModel;
};

const coefficients = breachModel.coefficients as Record<string, number>;
const featureMeans = modelRecord.feature_means;
const orgProfiles = modelRecord.org_profiles ?? [];
const conformalModel = modelRecord.conformal_size_model;
const hasLinearShapMeans =
  featureMeans !== undefined &&
  breachModel.feature_names.every(
    (name) => typeof featureMeans[name] === "number",
  );

export const modelMetadata = {
  feature_names: breachModel.feature_names,
  entity_types: breachModel.entity_types,
  breach_types: breachModel.breach_types,
  locations: breachModel.locations,
  org_profiles: orgProfiles,
  threshold: breachModel.threshold,
  positive_rate: breachModel.positive_rate,
  baseline_rate: breachModel.baseline_rate,
  has_business_associate_signal:
    Math.abs(coefficients["business_associate"] ?? 0) > 1e-9,
  contribution_method: (hasLinearShapMeans
    ? "linear-shap"
    : "linear-terms") as ContributionMethod,
};

export function formatFeatureLabel(feature: string): string {
  if (feature === "n_locations") return "Locations selected";
  if (feature === "business_associate") return "Business associate involved";
  if (feature === "interaction=hacking_x_healthcare_provider") {
    return "Interaction: Hacking × Healthcare Provider";
  }
  if (feature === "interaction=hacking_x_n_locations") {
    return "Interaction: Hacking × Location count";
  }
  if (feature.startsWith("interaction=")) {
    return `Interaction: ${feature
      .slice("interaction=".length)
      .replaceAll("_x_", " × ")
      .replaceAll("_", " ")}`;
  }
  if (feature.startsWith("org_profile=")) {
    return `Org profile: ${feature.slice("org_profile=".length)}`;
  }
  return feature
    .replace(/^(entity_type|breach_type|location)=/, "")
    .replaceAll("_", " ");
}

export function sigmoid(value: number): number {
  if (value >= 0) {
    const exp = Math.exp(-value);
    return 1 / (1 + exp);
  }
  const exp = Math.exp(value);
  return exp / (1 + exp);
}

export function buildFeatureVector(input: RiskInput): number[] {
  if (!breachModel.entity_types.includes(input.entityType as never)) {
    throw new Error("Invalid reporting entity.");
  }
  if (!breachModel.breach_types.includes(input.breachType as never)) {
    throw new Error("Invalid incident type.");
  }
  if (!input.locations.length) {
    throw new Error("Select at least one location.");
  }
  const locations = [...new Set(input.locations)];
  if (
    locations.some(
      (location) =>
        !breachModel.locations.includes(location as never),
    )
  ) {
    throw new Error("Invalid information location.");
  }

  const orgProfile = input.orgProfile ?? "Other / Unspecified";
  if (orgProfiles.length > 0 && !orgProfiles.includes(orgProfile)) {
    throw new Error("Invalid organization profile.");
  }

  const values = new Map<string, number>();
  for (const name of breachModel.feature_names) values.set(name, 0);
  values.set(`entity_type=${input.entityType}`, 1);
  values.set("business_associate", input.isBusinessAssociate ? 1 : 0);
  values.set(`breach_type=${input.breachType}`, 1);
  for (const location of locations) {
    values.set(`location=${location}`, 1);
  }
  values.set("n_locations", locations.length);
  values.set(
    "interaction=hacking_x_healthcare_provider",
    input.entityType === "Healthcare Provider" &&
      input.breachType === "Hacking/IT Incident"
      ? 1
      : 0,
  );
  values.set(
    "interaction=hacking_x_n_locations",
    input.breachType === "Hacking/IT Incident" ? locations.length : 0,
  );
  if (orgProfiles.length > 0) {
    values.set(`org_profile=${orgProfile}`, 1);
  }

  return breachModel.feature_names.map((name) => values.get(name) ?? 0);
}

function predictConformalSize(vector: number[]): SizeInterval | null {
  if (!conformalModel) return null;
  let log10Pred = conformalModel.intercept;
  for (let i = 0; i < breachModel.feature_names.length; i += 1) {
    const name = breachModel.feature_names[i];
    log10Pred += (conformalModel.coefficients[name] ?? 0) * vector[i];
  }
  const minCount = conformalModel.min_individuals ?? 500;
  const toCount = (logVal: number) =>
    Math.max(minCount, Math.round(Math.pow(10, Math.min(logVal, 8.5))));

  return {
    point_estimate: toCount(log10Pred),
    lower_80: toCount(log10Pred - conformalModel.q80_log10),
    upper_80: toCount(log10Pred + conformalModel.q80_log10),
    lower_90: toCount(log10Pred - conformalModel.q90_log10),
    upper_90: toCount(log10Pred + conformalModel.q90_log10),
    empirical_coverage_80: conformalModel.empirical_coverage_80_holdout,
    empirical_coverage_90: conformalModel.empirical_coverage_90_holdout,
  };
}

export function scoreRisk(input: RiskInput): RiskPrediction {
  const vector = buildFeatureVector(input);
  let baseValue = breachModel.intercept;
  const contributions = breachModel.feature_names.map((feature, index) => {
    const coef = coefficients[feature] ?? 0;
    const x = vector[index];
    if (hasLinearShapMeans && featureMeans) {
      const mean = featureMeans[feature];
      baseValue += coef * mean;
      return {
        feature,
        value: coef * (x - mean),
      };
    }
    return {
      feature,
      value: coef * x,
    };
  });
  const rawScore =
    baseValue +
    contributions.reduce((total, contribution) => total + contribution.value, 0);

  return {
    calibrated_probability: sigmoid(rawScore),
    baseline_rate: breachModel.baseline_rate,
    raw_score: rawScore,
    log_odds: rawScore,
    base_value: baseValue,
    contribution_method: modelMetadata.contribution_method,
    contributions: contributions.sort(
      (a, b) => Math.abs(b.value) - Math.abs(a.value) ||
        a.feature.localeCompare(b.feature),
    ),
    size_interval: predictConformalSize(vector),
  };
}

export function formatLogOdds(logOdds: number): string {
  const sign = logOdds >= 0 ? "+" : "";
  return `${sign}${logOdds.toFixed(3)} log-odds`;
}

export const predictRisk = scoreRisk;
export const calculateRisk = scoreRisk;
