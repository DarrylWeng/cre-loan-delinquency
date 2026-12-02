import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts import train_models as training
from scripts.prepare_data import FEMA_FEATURES, HISTORY_FEATURES, LOAN_FEATURES


class TrainingTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            "payment_30_59": [0, 1, 0, 1], "balance": [100., 200., 300., 400.],
            "note_rate": [2., np.nan, 6., 4.], "loan_age_months": [12., 24., 36., 48.],
            "remaining_term_months": [60., 48., 36., 24.], "acquisition_ltv": [50., 60., 70., 80.],
            "underwritten_dscr": [2., 1., 2., 1.], "property_state": ["CA", "NY", "CA", "NY"],
            "disasters_12m": [0., 1., 2., 3.], "disaster_last_3m": [0., 1., 0., 1.],
            "months_since_disaster": [12., 0., 6., 1.], "label": [0, 1, 0, 1],
            "loan_id": ["1", "2", "3", "4"], "prediction_date": ["2020-03-31"] * 4,
            "label_reason": ["complete_followup", "delinquency", "complete_followup", "delinquency"],
        })

    def test_review_budget_is_applied_separately_in_each_quarter(self):
        flags = training.top_decile(np.array([.9, .8, .2, .1]),
                                    np.array(["2020-03-31", "2020-03-31", "2020-06-30", "2020-06-30"]))
        np.testing.assert_array_equal(flags, [True, False, True, False])

    def test_tied_scores_do_not_expand_the_review_budget(self):
        scores, quarters = np.ones(20), np.repeat("2020-03-31", 20)
        first = training.top_decile(scores, quarters)
        self.assertEqual(first.sum(), 2)
        np.testing.assert_array_equal(first, training.top_decile(scores, quarters))

    def test_metrics_use_ranked_scores_and_quarterly_flags(self):
        result = training.evaluate(np.array([1, 0, 1, 0]), np.array([.9, .8, .2, .1]),
                                   np.array(["2020-03-31", "2020-03-31", "2020-06-30", "2020-06-30"]))
        self.assertAlmostEqual(result["average_precision"], 5 / 6)
        self.assertEqual(result["recall_top10"], 1.)
        self.assertEqual(result["precision_top10"], 1.)
        self.assertEqual(result["false_negatives_top10"], 0)

    def test_imputation_and_categories_are_fitted_only_on_training_data(self):
        train = self.frame()
        processor = training.make_preprocessor(LOAN_FEATURES, scale=False)
        processor.fit(train)
        imputer = processor.named_transformers_["numeric"].named_steps["impute"]
        self.assertEqual(imputer.statistics_[2], 4.)
        dev = train.copy()
        dev["note_rate"] = 999.
        dev["property_state"] = "ZZ"
        processor.transform(dev)
        self.assertEqual(imputer.statistics_[2], 4.)
        self.assertNotIn("ZZ", processor.named_transformers_["state"].categories_[0])
        names = processor.get_feature_names_out()
        self.assertFalse(any("label" in name or "loan_id" in name or "prediction_date" in name for name in names))
        self.assertFalse(any("disaster" in name for name in names))

    def test_only_history_variants_use_prior_payments(self):
        frame = self.frame().assign(**{feature: 0. for feature in HISTORY_FEATURES})
        for name, (family, features) in training.MODELS.items():
            with self.subTest(model=name):
                processor = training.make_preprocessor(features, scale=family == "logistic")
                processor.fit(frame)
                names = processor.get_feature_names_out()
                self.assertEqual("numeric__late_30_59_months_12m" in names, "history" in name)
                self.assertEqual("numeric__disasters_12m" in names, name.endswith("_fema"))

    def test_wired_models_can_fit_a_small_separable_training_set(self):
        frame = pd.concat([self.frame()] * 30, ignore_index=True)
        target = frame["label"].to_numpy()
        for family, params in [("logistic", {"C": 1., "class_weight": None}),
                               ("xgboost", {"max_depth": 2, "n_estimators": 30, "scale_pos_weight": 1.})]:
            with self.subTest(family=family):
                processor = training.make_preprocessor(LOAN_FEATURES + FEMA_FEATURES, scale=family == "logistic")
                X = processor.fit_transform(frame)
                model = training.make_model(family, params)
                model.fit(X, target)
                scores = model.predict_proba(X)[:, 1]
                self.assertGreater(average_precision_score(target, scores), .99)

    def test_ablations_hold_tree_settings_fixed_and_change_only_history_columns(self):
        frame = self.frame().assign(**{feature: 0. for feature in HISTORY_FEATURES})
        params = {"max_depth": 2, "n_estimators": 5, "scale_pos_weight": 1.}
        variants = training.fit_history_ablations(frame, params)
        for name, expected in [("payment_history", (True, False)),
                               ("balance_and_rate", (False, True)),
                               ("full_history", (True, True))]:
            with self.subTest(variant=name):
                model = variants[name]
                features = model.named_steps["preprocess"].get_feature_names_out()
                self.assertEqual(("numeric__late_30_59_months_12m" in features,
                                  "numeric__balance_change_3m" in features), expected)
                self.assertNotIn("numeric__disasters_12m", features)
                self.assertTrue(all(model.named_steps["model"].get_params()[key] == value
                                    for key, value in params.items()))

    def test_bad_score_values_are_rejected(self):
        with self.assertRaises(ValueError):
            training.evaluate(np.array([0, 1]), np.array([.2, np.nan]), np.array(["q1", "q1"]))

    def test_loading_checks_split_counts_against_preparation_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "data/processed"
            output.mkdir(parents=True)
            self.frame().to_csv(output / "dev.csv", index=False)
            summary = {"splits": {"dev": {"observations": 5, "positives": 2}}}
            with self.assertRaisesRegex(ValueError, "counts"):
                training.load_split(root, "dev", summary)


if __name__ == "__main__":
    unittest.main()
