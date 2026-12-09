import math
import unittest

from api.predict import (
    FEATURE_META,
    build_feature_vector,
    make_prediction,
)


class PredictionApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payload = {
            "entity_type": "Healthcare Provider",
            "business_associate": False,
            "breach_type": "Hacking/IT Incident",
            "locations": ["Email", "Network Server"],
            "has_description": True,
            "concerns": ["none"],
        }

    def test_feature_vector_uses_metadata_order_and_none_means_no_concern(self) -> None:
        vector = build_feature_vector(self.payload)
        positions = {
            feature: index for index, feature in enumerate(FEATURE_META["feature_names"])
        }

        self.assertEqual(len(vector), 29)
        self.assertEqual(vector[positions["entity_type=Healthcare Provider"]], 1.0)
        self.assertEqual(vector[positions["n_locations"]], 2.0)
        concern_total = sum(
            vector[positions[f"concern={name}"]]
            for name in FEATURE_META["concerns"]
        )
        self.assertEqual(concern_total, 0.0)

    def test_prediction_contributions_explain_raw_score_and_are_sorted(self) -> None:
        result = make_prediction(self.payload)
        contributions = result["contributions"]

        self.assertEqual(result["baseline_rate"], 0.34635)
        self.assertEqual(len(contributions), 29)
        self.assertTrue(
            math.isclose(
                result["base_value"] + sum(item["value"] for item in contributions),
                result["raw_score"],
                abs_tol=1e-8,
            )
        )
        magnitudes = [abs(item["value"]) for item in contributions]
        self.assertEqual(magnitudes, sorted(magnitudes, reverse=True))
        self.assertGreaterEqual(result["calibrated_probability"], 0.0)
        self.assertLessEqual(result["calibrated_probability"], 1.0)

    def test_rejects_unknown_feature_values(self) -> None:
        self.payload["concerns"] = ["not-a-concern"]
        with self.assertRaisesRegex(ValueError, "unsupported value"):
            build_feature_vector(self.payload)


if __name__ == "__main__":
    unittest.main()
