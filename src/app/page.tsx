"use client";

import { useMemo, useState, type FormEvent } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  Check,
  ChevronDown,
  CircleHelp,
  ClipboardCheck,
  Database,
  LoaderCircle,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import {
  formatFeatureLabel,
  formatLogOdds,
  modelMetadata,
  scoreRisk,
  type RiskPrediction,
} from "@/lib/riskEngine";

type PredictionProfile = {
  entityType: string;
  orgProfile: string;
  isBusinessAssociate: boolean;
  breachType: string;
  locations: string[];
};

function formatCount(value: number) {
  return new Intl.NumberFormat("en-US", {
    notation: value >= 1_000_000 ? "compact" : "standard",
    maximumFractionDigits: value >= 1_000_000 ? 1 : 0,
  }).format(value);
}

function percent(value: number) {
  return new Intl.NumberFormat("en-US", {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(value);
}

export default function Home() {
  const metadata = modelMetadata;
  const [entityType, setEntityType] = useState("Healthcare Provider");
  const [orgProfile, setOrgProfile] = useState(
    metadata.org_profiles[0] ?? "Other / Unspecified",
  );
  const [businessAssociate, setBusinessAssociate] = useState(false);
  const [breachType, setBreachType] = useState("Hacking/IT Incident");
  const [locations, setLocations] = useState<string[]>(["Network Server"]);
  const [prediction, setPrediction] = useState<RiskPrediction | null>(null);
  const [predictionProfile, setPredictionProfile] =
    useState<PredictionProfile | null>(null);
  const [error, setError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [explanation, setExplanation] = useState("");
  const [explanationError, setExplanationError] = useState("");
  const [isExplaining, setIsExplaining] = useState(false);

  const strongestContributions = useMemo(
    () => prediction?.contributions.slice(0, 6) ?? [],
    [prediction],
  );
  const maxContribution = Math.max(
    ...strongestContributions.map((item) => Math.abs(item.value)),
    0.0001,
  );
  const currentProfile: PredictionProfile = {
    entityType,
    orgProfile,
    isBusinessAssociate: businessAssociate,
    breachType,
    locations,
  };
  const profileIsStale =
    predictionProfile !== null &&
    JSON.stringify(currentProfile) !== JSON.stringify(predictionProfile);

  function toggleValue(
    value: string,
    current: string[],
    update: (next: string[]) => void,
  ) {
    update(
      current.includes(value)
        ? current.filter((item) => item !== value)
        : [...current, value],
    );
  }

  async function submitPrediction(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!metadata || isSubmitting || isExplaining) return;
    if (locations.length === 0) {
      setError("Select at least one location to continue.");
      return;
    }

    setError("");
    setPrediction(null);
    setPredictionProfile(null);
    setExplanation("");
    setExplanationError("");
    setIsSubmitting(true);
    const profile: PredictionProfile = {
      entityType,
      orgProfile,
      isBusinessAssociate: businessAssociate,
      breachType,
      locations: [...locations],
    };
    try {
      setPrediction(
        scoreRisk({
          entityType: profile.entityType,
          orgProfile: profile.orgProfile,
          isBusinessAssociate: profile.isBusinessAssociate,
          breachType: profile.breachType,
          locations: profile.locations,
        }),
      );
      setPredictionProfile(profile);
    } catch (cause: unknown) {
      setError(
        cause instanceof Error ? cause.message : "Prediction request failed.",
      );
    } finally {
      setIsSubmitting(false);
    }
  }

  async function requestExplanation() {
    if (!prediction || !predictionProfile || isExplaining || profileIsStale) return;

    setExplanation("");
    setExplanationError("");
    setIsExplaining(true);
    try {
      const response = await fetch("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entityType: predictionProfile.entityType,
          orgProfile: predictionProfile.orgProfile,
          isBusinessAssociate: predictionProfile.isBusinessAssociate,
          breachType: predictionProfile.breachType,
          location: predictionProfile.locations,
        }),
      });
      const result = (await response.json()) as {
        explanation?: unknown;
        error?: unknown;
      };
      if (!response.ok) {
        throw new Error(
          typeof result.error === "string"
            ? result.error
            : "AI explanation request failed.",
        );
      }
      if (typeof result.explanation !== "string" || !result.explanation.trim()) {
        throw new Error("Groq returned no explanation.");
      }
      setExplanation(result.explanation);
    } catch (cause: unknown) {
      setExplanationError(
        cause instanceof Error ? cause.message : "AI explanation request failed.",
      );
    } finally {
      setIsExplaining(false);
    }
  }

  const aboveBaseline =
    prediction !== null &&
    prediction.calibrated_probability >= prediction.baseline_rate;

  return (
    <main className="dashboard">
      <header className="topbar">
        <Link className="brand" href="/" aria-label="BreachSignal home">
          <span className="brand-mark">
            <ShieldCheck size={21} strokeWidth={2.2} />
          </span>
          <span>
            <strong>BreachSignal</strong>
            <small>RISK INTELLIGENCE</small>
          </span>
        </Link>
        <div className="topbar-status">
          <span className="status-dot" />
          MODEL READY
          <span className="topbar-divider" />
          <span className="model-version">
            {metadata.contribution_method === "linear-shap"
              ? "L2 LOGISTIC · LINEAR-SHAP"
              : "L2 LOGISTIC · LOG-ODDS"}
          </span>
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow">
          <Activity size={15} />
          HIPAA MEGA-BREACH TRIAGE
        </div>
        <h1>Estimate mega-breach severity at early triage.</h1>
        <p>
          Estimate the likelihood that a reported HIPAA incident (&ge;500
          individuals) affects 100,000 or more individuals, then inspect which
          intake factors drive the score.
        </p>
      </section>

      <section className="dashboard-grid">
        <form className="panel assessment-panel" onSubmit={submitPrediction}>
          <div className="panel-heading">
            <div className="heading-icon">
              <ClipboardCheck size={19} />
            </div>
            <div>
              <h2>Incident profile</h2>
              <p>Use categories only. Do not enter protected health information.</p>
            </div>
          </div>

            <>
              <label className="field-label" htmlFor="entity-type">
                Reporting entity
              </label>
              <div className="select-wrap">
                <select
                  id="entity-type"
                  value={entityType}
                  onChange={(event) => setEntityType(event.target.value)}
                >
                  {metadata.entity_types
                    .filter((value) => value !== "Unknown")
                    .map((value) => (
                      <option key={value}>{value}</option>
                    ))}
                </select>
                <ChevronDown size={17} />
              </div>

              {metadata.org_profiles.length > 0 && (
                <>
                  <label className="field-label" htmlFor="org-profile">
                    Organization profile
                  </label>
                  <div className="select-wrap">
                    <select
                      id="org-profile"
                      value={orgProfile}
                      onChange={(event) => setOrgProfile(event.target.value)}
                    >
                      {metadata.org_profiles.map((value) => (
                        <option key={value}>{value}</option>
                      ))}
                    </select>
                    <ChevronDown size={17} />
                  </div>
                </>
              )}

              <label className="field-label" htmlFor="breach-type">
                Incident type
              </label>
              <div className="select-wrap">
                <select
                  id="breach-type"
                  value={breachType}
                  onChange={(event) => setBreachType(event.target.value)}
                >
                  {metadata.breach_types
                    .filter((value) => value !== "Unknown")
                    .map((value) => (
                      <option key={value}>{value}</option>
                    ))}
                </select>
                <ChevronDown size={17} />
              </div>

              <fieldset className="choice-group">
                <legend>Information location</legend>
                <div className="choice-grid">
                  {metadata.locations.map((value) => (
                    <label className="check-option" key={value}>
                      <input
                        type="checkbox"
                        checked={locations.includes(value)}
                        onChange={() =>
                          toggleValue(value, locations, setLocations)
                        }
                      />
                      <span className="custom-check">
                        <Check size={13} />
                      </span>
                      <span>{value}</span>
                    </label>
                  ))}
                </div>
              </fieldset>

              {metadata.has_business_associate_signal && (
                <div className="toggle-list">
                  <label className="toggle-row">
                    <span>
                      <strong>Business associate involved</strong>
                      <small>A third-party business associate is involved</small>
                    </span>
                    <input
                      type="checkbox"
                      checked={businessAssociate}
                      onChange={(event) =>
                        setBusinessAssociate(event.target.checked)
                      }
                    />
                    <span className="toggle-switch" />
                  </label>
                </div>
              )}

              {error && (
                <div className="error-box" role="alert">
                  <CircleHelp size={17} />
                  <span>{error}</span>
                </div>
              )}

              <button
                className="submit-button"
                type="submit"
                disabled={isSubmitting || isExplaining}
              >
                {isSubmitting ? (
                  <LoaderCircle className="spin" size={18} />
                ) : (
                  <Sparkles size={18} />
                )}
                {isSubmitting ? "Calculating risk…" : "Calculate risk"}
              </button>
              <p className="form-footnote">
                Structured selections only · No incident text is collected
              </p>
            </>
        </form>

        <section className="results-column" aria-live="polite">
          <div className="panel result-panel">
            <div className="panel-heading result-heading">
              <div className="heading-icon result-icon">
                <Activity size={19} />
              </div>
              <div>
                <h2>Risk assessment</h2>
                <p>Calibrated probability for a mega-breach outcome</p>
              </div>
            </div>

            {prediction ? (
              <>
                <div className="risk-score">
                  <span>{percent(prediction.calibrated_probability)}</span>
                  <span
                    className={`risk-comparison ${aboveBaseline ? "above" : "below"}`}
                  >
                    {aboveBaseline ? (
                      <ArrowUpRight size={15} />
                    ) : (
                      <ArrowDownRight size={15} />
                    )}
                    {(
                      Math.abs(
                        prediction.calibrated_probability -
                          prediction.baseline_rate,
                      ) * 100
                    ).toFixed(1)} pp{" "}
                    {aboveBaseline ? "above" : "below"} baseline
                  </span>
                </div>
                <div className="log-odds">
                  {formatLogOdds(prediction.log_odds)}
                </div>
                <div className="risk-meter">
                  <span
                    className="risk-meter-value"
                    style={{
                      width: `${prediction.calibrated_probability * 100}%`,
                    }}
                  />
                  <span
                    className="risk-meter-baseline"
                    style={{
                      left: `${prediction.baseline_rate * 100}%`,
                    }}
                    title={`Historical baseline: ${percent(prediction.baseline_rate)}`}
                  />
                </div>
                <div className="meter-labels">
                  <span>0%</span>
                  <span>Historical baseline {percent(prediction.baseline_rate)}</span>
                  <span>100%</span>
                </div>
                <div className="outcome-note">
                  Estimated likelihood that a reported incident (&ge;500
                  individuals) affects <strong>100,000+ individuals</strong>.
                </div>
                {prediction.size_interval && (
                  <div className="outcome-note" style={{ marginTop: "0.75rem" }}>
                    <strong>Expected scale (conformal range):</strong>{" "}
                    {formatCount(prediction.size_interval.lower_80)} &ndash;{" "}
                    {formatCount(prediction.size_interval.upper_80)} individuals
                    (80% target;{" "}
                    {percent(prediction.size_interval.empirical_coverage_80)}{" "}
                    2024&ndash;2026 empirical coverage) · Median estimate{" "}
                    <strong>
                      {formatCount(prediction.size_interval.point_estimate)}
                    </strong>
                    .
                  </div>
                )}
              </>
            ) : (
              <div className="empty-result">
                <div className="empty-result-mark">
                  <Activity size={22} />
                </div>
                <strong>Your assessment will appear here</strong>
                <span>Complete the incident profile to run the model.</span>
              </div>
            )}
          </div>

          <div className="panel drivers-panel">
            <div className="panel-heading drivers-heading">
              <div className="heading-icon drivers-icon">
                <Database size={18} />
              </div>
              <div>
                <h2>Top model drivers</h2>
                <p>
                  {metadata.contribution_method === "linear-shap"
                    ? "Exact linear-SHAP contributions to the log-odds score"
                    : "Additive log-odds term contributions (w × x) from intake features"}
                </p>
              </div>
            </div>
            {prediction ? (
              <div className="contribution-list">
                {strongestContributions.map((item) => {
                  const positive = item.value >= 0;
                  return (
                    <div className="contribution-row" key={item.feature}>
                      <div className="contribution-label">
                        <span>{formatFeatureLabel(item.feature)}</span>
                        <strong className={positive ? "contribution-up" : "contribution-down"}>
                          {positive ? "+" : ""}
                          {item.value.toFixed(3)}
                        </strong>
                      </div>
                      <div className="contribution-track">
                        <span
                          className={positive ? "bar-positive" : "bar-negative"}
                          style={{
                            width: `${(Math.abs(item.value) / maxContribution) * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
                <p className="shap-note">
                  Positive values push the raw score higher; negative values
                  push it lower. These are not percentage-point changes.
                </p>
                <button
                  className="explain-button"
                  type="button"
                  onClick={requestExplanation}
                  disabled={isExplaining || profileIsStale}
                >
                  {isExplaining ? (
                    <LoaderCircle className="spin" size={16} />
                  ) : (
                    <Sparkles size={16} />
                  )}
                  {isExplaining ? "Preparing analyst summary…" : "Generate analyst summary"}
                </button>
                <p className="external-sharing-note">
                  Sends only structured incident categories, risk probability,
                  and top SHAP values to Groq. No free text or PHI is included.
                </p>
                {profileIsStale && (
                  <p className="explanation-error" role="status">
                    Recalculate risk before generating a summary for the changed
                    profile.
                  </p>
                )}
                {explanationError && (
                  <p className="explanation-error" role="alert">
                    {explanationError}
                  </p>
                )}
                {explanation && (
                  <div className="analyst-summary">
                    <h3>Analyst summary</h3>
                    <p>{explanation}</p>
                  </div>
                )}
              </div>
            ) : (
              <div className="drivers-empty">
                <span>Driver explanations appear after a risk assessment.</span>
              </div>
            )}
          </div>

          <div className="model-note">
            <span className="note-icon">
              <CircleHelp size={16} />
            </span>
            <p>
              This model is decision support and not legal advice, a legal
              determination, or a substitute for incident response review.
            </p>
          </div>
        </section>
      </section>

      <footer className="page-footer">
        <span>
          <span className="footer-dot" /> Local TypeScript model ready
        </span>
        <span>
          Time-weighted baseline · {percent(metadata.baseline_rate)}
        </span>
      </footer>
    </main>
  );
}
