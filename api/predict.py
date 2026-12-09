"""Vercel serverless handler for the HIPAA mega-breach risk model."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

if __package__:
    from ._lgbm_shap import calibrated_probability, load_artifacts, predict_raw
else:
    from _lgbm_shap import calibrated_probability, load_artifacts, predict_raw


BASELINE_RATE = 0.34635
MAX_REQUEST_BYTES = 64 * 1024
MODEL, FEATURE_META = load_artifacts()


def _boolean(value: Any, field: str) -> float:
    if isinstance(value, bool):
        return float(value)
    raise ValueError(f"{field} must be a boolean.")


def _selected_values(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        values = value
    else:
        raise ValueError(f"{field} must be a string or a list of strings.")
    return list(dict.fromkeys(values))


def build_feature_vector(payload: dict[str, Any]) -> list[float]:
    feature_values: dict[str, float] = {}
    entity_type = payload.get("entity_type")
    breach_type = payload.get("breach_type")
    if entity_type not in FEATURE_META["entity_types"]:
        raise ValueError("entity_type must be one of the published entity_types.")
    if breach_type not in FEATURE_META["breach_types"]:
        raise ValueError("breach_type must be one of the published breach_types.")

    locations = _selected_values(payload.get("locations"), "locations")
    if not locations or any(item not in FEATURE_META["locations"] for item in locations):
        raise ValueError("Select at least one valid location.")
    concerns = _selected_values(payload.get("concerns", []), "concerns")
    concerns = [concern for concern in concerns if concern != "none"]
    if any(item not in FEATURE_META["concerns"] for item in concerns):
        raise ValueError("concerns contains an unsupported value.")

    for value in FEATURE_META["entity_types"]:
        feature_values[f"entity_type={value}"] = float(value == entity_type)
    feature_values["business_associate"] = _boolean(
        payload.get("business_associate"), "business_associate"
    )
    for value in FEATURE_META["breach_types"]:
        feature_values[f"breach_type={value}"] = float(value == breach_type)
    for value in FEATURE_META["locations"]:
        feature_values[f"location={value}"] = float(value in locations)
    feature_values["n_locations"] = float(len(locations))

    has_description = payload.get("has_description", False)
    feature_values["has_description"] = _boolean(has_description, "has_description")
    for concern in FEATURE_META["concerns"]:
        feature_values[f"concern={concern}"] = float(concern in concerns)

    feature_names = FEATURE_META["feature_names"]
    if len(feature_values) != len(feature_names):
        raise ValueError("Feature metadata does not match the model input shape.")
    return [feature_values[name] for name in feature_names]


def make_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    feature_vector = build_feature_vector(payload)
    raw_score, baseline_value, contributions = predict_raw(MODEL, feature_vector)
    sorted_contributions = sorted(
        (
            {"feature": feature_name, "value": value}
            for feature_name, value in zip(FEATURE_META["feature_names"], contributions)
        ),
        key=lambda item: (-abs(item["value"]), item["feature"]),
    )
    return {
        "calibrated_probability": calibrated_probability(
            raw_score, FEATURE_META["calibration"]
        ),
        "baseline_rate": BASELINE_RATE,
        "raw_score": raw_score,
        "base_value": baseline_value,
        "contributions": sorted_contributions,
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(encoded)

    def _is_prediction_path(self) -> bool:
        return urlparse(self.path).path == "/api/predict"

    def do_GET(self) -> None:
        if not self._is_prediction_path():
            self._send_json(404, {"error": "Not found."})
            return
        self._send_json(200, FEATURE_META)

    def do_POST(self) -> None:
        if not self._is_prediction_path():
            self._send_json(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(415, {"error": "Content-Type must be application/json."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length."})
            return
        if content_length <= 0:
            self._send_json(400, {"error": "A JSON request body is required."})
            return
        if content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Request body is too large."})
            return

        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must contain valid JSON."})
            return
        if not isinstance(payload, dict):
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return

        try:
            result = make_prediction(payload)
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        self._send_json(200, result)

    def do_PUT(self) -> None:
        self._send_json(405, {"error": "Method not allowed."})

    def do_PATCH(self) -> None:
        self._send_json(405, {"error": "Method not allowed."})

    def do_DELETE(self) -> None:
        self._send_json(405, {"error": "Method not allowed."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8765"))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"Prediction API listening on http://127.0.0.1:{port}/api/predict")
        server.serve_forever()
