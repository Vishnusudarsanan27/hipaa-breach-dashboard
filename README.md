# BreachSignal

BreachSignal is a HIPAA mega-breach risk prediction dashboard. It estimates the
likelihood that a reported incident affects 100,000 or more individuals and
shows the model's top TreeSHAP feature contributions.

The interface sends structured incident categories and boolean flags only. It
does not ask for incident descriptions or patient information. Do not submit
protected health information (PHI). This model is decision support, not legal
advice, an incident-response determination, or a claim of HIPAA compliance.

## Run locally

Install the JavaScript dependencies with `npm install`. Start the Python API in
one terminal:

```bash
python3 api/predict.py
```

In another terminal, start Next.js with its local API proxy enabled:

```bash
PREDICTION_API_ORIGIN=http://127.0.0.1:8765 npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The Python service also
accepts direct requests at `http://127.0.0.1:8765/api/predict`.

## Prediction API

- `GET /api/predict` returns feature vocabularies and model metadata.
- `POST /api/predict` accepts `entity_type`, `business_associate`,
  `breach_type`, `locations`, `has_description`, and `concerns`.
- Use `["none"]` for `concerns` when no known concern is selected.
- The response includes the calibrated probability, historical baseline rate,
  raw score, base value, and SHAP contributions sorted by absolute magnitude.

The Vercel Python function is `api/predict.py`; `vercel.json` bundles the
`model/` artifacts with it. Locally, the same handler can be run directly with
Python without additional packages.

## Optional AI summary

The dashboard can request a two-paragraph analyst summary through
`POST /api/explain`. Configure the server-only `GROQ_API_KEY` environment
variable to enable it. The route validates incident categories and model
features against `model/feature_meta.json`; it sends only those structured
values, the calibrated probability, and top SHAP values to Groq using the
`llama-3.3-70b-versatile` model. No free-text incident description or PHI is
collected or forwarded. The dashboard discloses this external transfer next to
the explicit summary button.

## Validation

```bash
npm run lint
npm run build
python3 -m unittest discover -s tests
```
