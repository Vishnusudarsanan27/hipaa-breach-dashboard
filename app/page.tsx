"use client";

import { useEffect, useMemo, useState, type FormEvent } from "react";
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

type FeatureMeta = {
  feature_names: string[];
  entity_types: string[];
  breach_types: string[];
  locations: string[];
  concerns: string[];
  threshold: number;
  positive_rate: number;
  cv_pr_auc: number;
  cv_roc_auc: number;
};

type Contribution = {
  feature: string;
  value: number;
};

type Prediction = {
  calibrated_probability: number;
  baseline_rate: number;
  raw_score: number;
  base_value: number;
  contributions: Contribution[];
};

type PredictionProfile = {
  entityType: string;
  isBusinessAssociate: boolean;
  breachType: string;
  locations: string[];
  hasDescription: boolean;
  concerns: string[];
};

const API_PATH = "/api/predict";

function featureLabel(feature: string) {
  return feature
    .replace(/^(entity_type|breach_type|location|concern)=/, "")
    .replaceAll("_", " ");
}

function percent(value: number) {
  return new Intl.NumberFormat("en-US", {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(value);
}

export default function Home() {
  const [metadata, setMetadata] = useState<FeatureMeta | null>(null);
  const [metadataError, setMetadataError] = useState("");
  const [entityType, setEntityType] = useState("Healthcare Provider");
  const [businessAssociate, setBusinessAssociate] = useState(false);
  const [breachType, setBreachType] = useState("Hacking/IT Incident");
  const [locations, setLocations] = useState<string[]>(["Network Server"]);
  const [hasDescription, setHasDescription] = useState(false);
  const [concerns, setConcerns] = useState<string[]>([]);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predictionProfile, setPredictionProfile] =
    useState<PredictionProfile | null>(null);
  const [error, setError] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [explanation, setExplanation] = useState("");
  const [explanationError, setExplanationError] = useState("");
  const [isExplaining, setIsExplaining] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    fetch(API_PATH, { signal: controller.signal })
      .then(async (response) => {
        const result = await response.json();
        if (!response.ok) {
          throw new Error(result.error ?? "Could not load model metadata.");
        }
        return result as FeatureMeta;
      })
      .then(setMetadata)
      .catch((cause: unknown) => {
        if (cause instanceof Error && cause.name === "AbortError") return;
        setMetadataError(
          cause instanceof Error ? cause.message : "Could not load model metadata.",
        );
      });
    return () => controller.abort();
  }, []);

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
    isBusinessAssociate: businessAssociate,
    breachType,
    locations,
    hasDescription,
    concerns,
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
      isBusinessAssociate: businessAssociate,
      breachType,
      locations: [...locations],
      hasDescription,
      concerns: [...concerns],
    };
    try {
      const response = await fetch(API_PATH, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          entity_type: profile.entityType,
          business_associate: profile.isBusinessAssociate,
          breach_type: profile.breachType,
          locations: profile.locations,
          has_description: profile.hasDescription,
          concerns: profile.concerns.length ? profile.concerns : ["none"],
        }),
      });
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.error ?? "Prediction request failed.");
      }
      setPrediction(result as Prediction);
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
          isBusinessAssociate: predictionProfile.isBusinessAssociate,
          breachType: predictionProfile.breachType,
          location: predictionProfile.locations,
          concern: predictionProfile.concerns.length
            ? predictionProfile.concerns
            : ["none"],
          probability: prediction.calibrated_probability,
          baselineRate: prediction.baseline_rate,
          topFactors: prediction.contributions.slice(0, 6),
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
        throw new Error("AI Gateway returned no explanation.");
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
          <span className="model-version">LIGHTGBM · TREE SHAP</span>
        </div>
      </header>

      <section className="hero">
        <div className="eyebrow">
          <Activity size={15} />
          HIPAA MEGA-BREACH RISK
        </div>
        <h1>See risk before it becomes a breach.</h1>
        <p>
          Estimate the likelihood that an incident affects 100,000 or more
          individuals, then see which factors are driving the model&apos;s
          assessment.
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

          {metadataError ? (
            <div className="error-box" role="alert">
              <CircleHelp size={17} />
              <span>{metadataError}</span>
            </div>
          ) : !metadata ? (
            <div className="loading-state">
              <LoaderCircle className="spin" size={20} />
              Loading model metadata…
            </div>
          ) : (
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
                  {metadata.entity_types.map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </select>
                <ChevronDown size={17} />
              </div>

              <label className="field-label" htmlFor="breach-type">
                Incident type
              </label>
              <div className="select-wrap">
                <select
                  id="breach-type"
                  value={breachType}
                  onChange={(event) => setBreachType(event.target.value)}
                >
                  {metadata.breach_types.map((value) => (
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

              <fieldset className="choice-group">
                <legend>Known risk indicators</legend>
                <label className="check-option no-concern">
                  <input
                    type="checkbox"
                    checked={concerns.length === 0}
                    onChange={() => setConcerns([])}
                  />
                  <span className="custom-check">
                    <Check size={13} />
                  </span>
                  <span>No known concern selected</span>
                </label>
                <div className="choice-grid concerns-grid">
                  {metadata.concerns.map((value) => (
                    <label className="check-option" key={value}>
                      <input
                        type="checkbox"
                        checked={concerns.includes(value)}
                        onChange={() =>
                          toggleValue(value, concerns, setConcerns)
                        }
                      />
                      <span className="custom-check">
                        <Check size={13} />
                      </span>
                      <span>{value.replaceAll("_", " ")}</span>
                    </label>
                  ))}
                </div>
              </fieldset>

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
                <label className="toggle-row">
                  <span>
                    <strong>Description available</strong>
                    <small>Incident includes a written description</small>
                  </span>
                  <input
                    type="checkbox"
                    checked={hasDescription}
                    onChange={(event) =>
                      setHasDescription(event.target.checked)
                    }
                  />
                  <span className="toggle-switch" />
                </label>
              </div>

              {error && (
                <div className="error-box" role="alert">
                  <CircleHelp size={17} />
                  <span>{error}</span>
                </div>
              )}

              <button
                className="submit-button"
                type="submit"
                disabled={!metadata || isSubmitting || isExplaining}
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
          )}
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
                  Estimated likelihood of an incident affecting{" "}
                  <strong>100,000+ individuals</strong>.
                </div>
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
                <p>Exact TreeSHAP contributions to the raw model score</p>
              </div>
            </div>
            {prediction ? (
              <div className="contribution-list">
                {strongestContributions.map((item) => {
                  const positive = item.value >= 0;
                  return (
                    <div className="contribution-row" key={item.feature}>
                      <div className="contribution-label">
                        <span>{featureLabel(item.feature)}</span>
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
                  and top SHAP values to Vercel AI Gateway. No free text or PHI
                  is included.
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
              Model estimates are decision support, not a legal determination
              or a substitute for incident response review.
            </p>
          </div>
        </section>
      </section>

      <footer className="page-footer">
        <span>
          <span className="footer-dot" /> Model service connected
        </span>
        <span>
          Historical baseline · {percent(metadata?.positive_rate ?? 0.34635)}
        </span>
      </footer>
    </main>
  );
}
