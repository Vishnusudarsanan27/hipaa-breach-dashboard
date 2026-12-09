"""Pure-Python prediction and TreeSHAP for the checked-in LightGBM model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


CALIBRATION_A = 1.1863127124215946
CALIBRATION_B = -0.4104037692947085
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    with (MODEL_DIR / "model.json").open(encoding="utf-8") as model_file:
        model = json.load(model_file)
    with (MODEL_DIR / "feature_meta.json").open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    feature_names = metadata.get("feature_names")
    if not isinstance(feature_names, list) or len(feature_names) != 29:
        raise ValueError("Expected feature metadata for the 29-feature model.")
    if model.get("feature_names") != [name.replace(" ", "_") for name in feature_names]:
        raise ValueError("Model and feature metadata are out of sync.")
    calibration = metadata.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError("Feature metadata does not contain Platt calibration.")
    try:
        calibration_a = float(calibration["a"])
        calibration_b = float(calibration["b"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Feature metadata contains invalid Platt calibration.") from error
    if not (
        math.isclose(calibration_a, CALIBRATION_A, rel_tol=0.0, abs_tol=0.0)
        and math.isclose(calibration_b, CALIBRATION_B, rel_tol=0.0, abs_tol=0.0)
    ):
        raise ValueError("Platt calibration does not match the deployed model.")
    if not model.get("tree_info"):
        raise ValueError("The LightGBM model does not contain any trees.")
    return model, metadata


def _cover(node: dict[str, Any]) -> float:
    return float(node.get("leaf_weight", node.get("internal_weight", 0.0)))


def _split_features(node: dict[str, Any]) -> set[int]:
    if "split_feature" not in node:
        return set()
    return (
        {int(node["split_feature"])}
        | _split_features(node["left_child"])
        | _split_features(node["right_child"])
    )


def _conditional_expectation(
    node: dict[str, Any],
    known_mask: int,
    feature_bits: dict[int, int],
    feature_vector: list[float],
    cache: dict[tuple[int, int], float],
) -> float:
    key = (id(node), known_mask)
    if key in cache:
        return cache[key]

    if "split_feature" not in node:
        result = float(node["leaf_value"])
    else:
        feature_index = int(node["split_feature"])
        left_child = node["left_child"]
        right_child = node["right_child"]
        if known_mask & (1 << feature_bits[feature_index]):
            child = (
                left_child
                if feature_vector[feature_index] <= float(node["threshold"])
                else right_child
            )
            result = _conditional_expectation(
                child, known_mask, feature_bits, feature_vector, cache
            )
        else:
            left_cover = _cover(left_child)
            right_cover = _cover(right_child)
            total_cover = left_cover + right_cover
            if total_cover == 0.0:
                result = 0.0
            else:
                result = (
                    left_cover
                    * _conditional_expectation(
                        left_child, known_mask, feature_bits, feature_vector, cache
                    )
                    + right_cover
                    * _conditional_expectation(
                        right_child, known_mask, feature_bits, feature_vector, cache
                    )
                ) / total_cover

    cache[key] = result
    return result


def _tree_contributions(
    root: dict[str, Any], feature_vector: list[float], feature_count: int
) -> list[float]:
    contributions = [0.0] * feature_count
    split_features = sorted(_split_features(root))
    feature_bits = {feature: index for index, feature in enumerate(split_features)}
    coalition_count = 1 << len(split_features)
    cache: dict[tuple[int, int], float] = {}
    coalition_values = [
        _conditional_expectation(
            root, coalition, feature_bits, feature_vector, cache
        )
        for coalition in range(coalition_count)
    ]

    feature_total = len(split_features)
    for local_index, feature_index in enumerate(split_features):
        feature_bit = 1 << local_index
        for coalition in range(coalition_count):
            if coalition & feature_bit:
                continue
            coalition_size = coalition.bit_count()
            weight = 1.0 / (
                feature_total * math.comb(feature_total - 1, coalition_size)
            )
            contributions[feature_index] += weight * (
                coalition_values[coalition | feature_bit] - coalition_values[coalition]
            )
    return contributions


def _leaf_value(node: dict[str, Any], feature_vector: list[float]) -> float:
    while "split_feature" in node:
        split_feature = int(node["split_feature"])
        if feature_vector[split_feature] <= float(node["threshold"]):
            node = node["left_child"]
        else:
            node = node["right_child"]
    return float(node["leaf_value"])


def _expected_value(node: dict[str, Any]) -> float:
    if "split_feature" not in node:
        return float(node["leaf_value"])

    left_child = node["left_child"]
    right_child = node["right_child"]
    left_cover = _cover(left_child)
    right_cover = _cover(right_child)
    total_cover = left_cover + right_cover
    if total_cover == 0.0:
        return (_expected_value(left_child) + _expected_value(right_child)) / 2.0
    return (
        left_cover * _expected_value(left_child)
        + right_cover * _expected_value(right_child)
    ) / total_cover


def predict_raw(
    model: dict[str, Any], feature_vector: list[float]
) -> tuple[float, float, list[float]]:
    feature_count = int(model["max_feature_idx"]) + 1
    if len(feature_vector) != feature_count:
        raise ValueError(f"Expected {feature_count} features.")

    baseline = 0.0
    raw_score = 0.0
    contributions = [0.0] * feature_count
    for tree_info in model["tree_info"]:
        root = tree_info["tree_structure"]
        baseline += _expected_value(root)
        raw_score += _leaf_value(root, feature_vector)
        tree_contributions = _tree_contributions(root, feature_vector, feature_count)
        for index, value in enumerate(tree_contributions):
            contributions[index] += value

    explained_score = baseline + math.fsum(contributions)
    if not math.isclose(explained_score, raw_score, rel_tol=1e-8, abs_tol=1e-8):
        raise ArithmeticError(
            "TreeSHAP contributions failed the model-score additivity check."
        )
    return raw_score, baseline, contributions


def calibrated_probability(raw_score: float, calibration: dict[str, Any]) -> float:
    calibrated_score = float(calibration["a"]) * raw_score + float(calibration["b"])
    if calibrated_score >= 0.0:
        return 1.0 / (1.0 + math.exp(-calibrated_score))
    exponent = math.exp(calibrated_score)
    return exponent / (1.0 + exponent)
