# BreachSignal

BreachSignal is a HIPAA mega-breach risk prediction dashboard. It estimates the
likelihood that a reported incident affects 100,000 or more individuals and
shows exact linear-SHAP feature contributions for a time-weighted L2 logistic
regression.

The interface sends structured incident categories and boolean flags only. It
does not ask for incident descriptions or patient information. Do not submit
protected health information (PHI). This model is decision support, not legal
advice, an incident-response determination, or a claim of HIPAA compliance.

## Run locally

Install the JavaScript dependencies with `npm install`, then start Next.js:

```bash
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). Scoring runs entirely in
TypeScript and does not require a Python model service.

## Prediction API

- The dashboard uses `src/data/breach_risk_model.json`.
- `src/lib/riskEngine.ts` provides pure TypeScript feature-vector construction,
  probability scoring, and additivity-preserving SHAP contributions.
- The model uses intake fields only. It does not use `has_description`, web
  descriptions, post-closure text, or any other post-closure leakage.
- The response includes calibrated probability, formatted log-odds, historical
  baseline rate, raw score, base value, and exact sorted contributions.

## Optional AI summary

The dashboard can request a two-paragraph analyst summary through
`POST /api/explain`. Configure the server-only `GROQ_API_KEY` environment
variable to enable it. The route validates incident categories and model
features and recomputes the prediction server-side; it sends only those
structured values, the calibrated probability, and top SHAP values to Groq using the
`qwen/qwen3.8-27b` model. No free-text incident description or PHI is
collected or forwarded. The dashboard discloses this external transfer next to
the explicit summary button.

## Validation

```bash
npm run lint
npm run build
```
