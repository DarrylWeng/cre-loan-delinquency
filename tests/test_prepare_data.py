import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

from scripts import prepare_data as prep


class PreparationTests(unittest.TestCase):
    def test_label_uses_next_twelve_months_and_includes_month_twelve(self):
        history = {24242: "Current", 24254: "60-89 Days Delinquent"}
        self.assertEqual(prep.outcome_label(24242, history, None), (1, "delinquency"))
        history = {m: "Current" for m in range(24242, 24255)}
        history[24255] = "90+ Days Delinquent"
        self.assertEqual(prep.outcome_label(24242, history, None), (0, "complete_followup"))

    def test_missing_future_month_cannot_be_labeled_healthy(self):
        history = {m: "Current" for m in range(24243, 24255) if m != 24248}
        self.assertEqual(prep.outcome_label(24242, history, None), (None, "incomplete_followup"))

    def test_full_repayment_requires_continuous_prior_followup(self):
        self.assertEqual(
            prep.outcome_label(24242, {24243: "Current"}, date(2020, 5, 15)),
            (0, "full_repayment"),
        )
        self.assertEqual(
            prep.outcome_label(24242, {}, date(2020, 5, 15)),
            (None, "incomplete_followup"),
        )
        self.assertEqual(
            prep.outcome_label(24242, {24243: "90+ Days Delinquent"}, date(2020, 5, 15)),
            (1, "delinquency"),
        )

    def test_repayment_after_horizon_or_with_later_reporting_does_not_resolve_censoring(self):
        self.assertEqual(
            prep.outcome_label(24242, {24243: "Current"}, date(2021, 4, 1)),
            (None, "incomplete_followup"),
        )
        self.assertEqual(
            prep.outcome_label(24242, {24243: "Current", 24245: "Current"}, date(2020, 5, 15)),
            (None, "incomplete_followup"),
        )

    def test_fema_windows_exclude_cutoff_and_future_declarations(self):
        events = {"CA": [date(2019, 3, 31), date(2019, 4, 1), date(2019, 12, 31),
                         date(2020, 1, 1), date(2020, 3, 31), date(2020, 4, 1)]}
        features = prep.disaster_features(events, "CA", date(2020, 3, 31))
        self.assertEqual(features, (4, 1, 0.0))
        self.assertEqual(prep.disaster_features(events, "NY", date(2020, 3, 31)), (0, 0, 12.0))

    def test_fema_count_collapses_county_rows_and_filters_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fema.csv"
            with path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["disasterNumber", "state", "declarationDate", "declarationType", "incidentType"])
                writer.writerows([
                    [1, "CA", "2020-01-01T00:00:00Z", "DR", "Flood"],
                    [1, "CA", "2020-01-01T00:00:00Z", "DR", "Flood"],
                    [2, "CA", "2020-02-01T00:00:00Z", "EM", "Flood"],
                    [3, "CA", "2020-02-01T00:00:00Z", "DR", "Biological"],
                ])
            events, stats = prep.load_fema(path)
            self.assertEqual(events, {"CA": [date(2020, 1, 1)]})
            self.assertEqual(stats["qualifying_declarations"], 1)

    def test_split_gaps_separate_full_outcome_windows(self):
        for day, expected in [(date(2017, 12, 31), "train"), (date(2018, 3, 31), None),
                              (date(2019, 3, 31), "dev"), (date(2021, 12, 31), "dev"),
                              (date(2022, 3, 31), None), (date(2023, 3, 31), "test"),
                              (date(2025, 6, 30), "test"), (date(2025, 9, 30), None)]:
            with self.subTest(day=day):
                self.assertEqual(prep.split_for(day), expected)

    def write_inputs(self, root):
        loan_dir = root / "data/raw/fannie_mae"
        fema_dir = root / "data/raw/fema"
        loan_dir.mkdir(parents=True)
        fema_dir.mkdir(parents=True)
        header = ["Loan Number", "Reporting Period Date", "Loan Payment Status", "SDQ Indicator",
                  "UPB - Current", "Note Rate", "Note Date", "Acquisition Date",
                  "Maturity Date - Current", "Loan Acquisition LTV", "Underwritten DSCR",
                  "Property State", "Liquidation/Prepayment Code", "Liquidation/Prepayment Date",
                  "Loan Ever 60+ Days Delinquent"]
        rows = []
        for loan, year, month in [("train-loan", 2017, 12), ("dev-loan", 2019, 3), ("test-loan", 2023, 3)]:
            for offset in range(13):
                total = year * 12 + month - 1 + offset
                y, m = divmod(total, 12)
                row = [loan, f"{y:04}-{m + 1:02}-01", "Current", "N", "$1,000.00", "5.0",
                       "2010-01-15", "2010-02-01", "2030-01-15", "70", "1.3", "VT", "", "", "Y"]
                rows.append(row)
                if loan == "train-loan" and offset == 0:
                    rows.append(row.copy())
        rows.append(["latest", "2026-06-01", "Current", "N", "$1,000.00", "5", "2020-01-01",
                     "2020-02-01", "2030-01-01", "70", "1.3", "CA", "", "", "N"])
        path = loan_dir / "FNMA_MF_Loan_Performance_Data_202606.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        with (fema_dir / "DisasterDeclarationsSummaries.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["disasterNumber", "state", "declarationDate", "declarationType", "incidentType"])
            writer.writerow([1, "VT", "2017-11-01T00:00:00Z", "DR", "Flood"])
        return path

    def test_build_removes_duplicates_preserves_raw_and_exports_only_eligible_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            before = raw.read_bytes()
            summary = prep.prepare(root)
            self.assertEqual(raw.read_bytes(), before)
            self.assertEqual(summary["exact_duplicates_removed"], 1)
            for split, day in [("train", "2017-12-31"), ("dev", "2019-03-31"), ("test", "2023-03-31")]:
                with (root / f"data/processed/{split}.csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["prediction_date"], day)
                self.assertEqual(rows[0]["label"], "0")
                self.assertEqual(rows[0]["balance"], "1000.0")
                self.assertNotIn("Loan Ever 60+ Days Delinquent", rows[0])
                self.assertNotIn("label_reason", prep.LOAN_FEATURES + prep.FEMA_FEATURES)

    def test_conflicting_duplicate_aborts_without_publishing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            with raw.open(newline="") as f:
                rows = list(csv.reader(f))
            rows[2][rows[0].index("UPB - Current")] = "$2,000.00"
            with raw.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                prep.prepare(root)
            self.assertFalse((root / "data/processed/train.csv").exists())

    def test_history_stops_at_prediction_and_starts_at_acquisition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            with raw.open(newline="") as f:
                header, *rows = csv.reader(f)
            for row in rows:
                if row[0] == "train-loan":
                    row[7] = "2017-09-01"
                    if row[1] == "2018-01-01":
                        row[2:4] = ["90+ Days Delinquent", "Y"]
            past = []
            for month, status, sdq in [(8, "90+ Days Delinquent", "Y"), (9, "Current", "N"),
                                       (10, "30-59 Days Delinquent", "N"), (11, "60-89 Days Delinquent", "Y")]:
                row = rows[0].copy()
                row[1:6] = [f"2017-{month:02}-01", status, sdq, "800", "4"]
                past.append(row)
            with raw.open("w", newline="") as f:
                csv.writer(f).writerows([header, *past, *rows])
            prep.prepare(root)
            with (root / "data/processed/train.csv").open(newline="") as f:
                example = next(row for row in csv.DictReader(f) if row["prediction_date"] == "2017-12-31")
            self.assertEqual(example["label"], "1")
            self.assertEqual(example["observed_months_12m"], "3")
            self.assertEqual(example["late_30_59_months_12m"], "1")
            self.assertEqual(example["late_60plus_months_12m"], "1")
            self.assertEqual(example["months_since_late"], "1")
            self.assertAlmostEqual(float(example["balance_change_3m"]), .25)
            self.assertAlmostEqual(float(example["note_rate_change_3m"]), 1.)
            with (root / "data/processed/dev.csv").open(newline="") as f:
                first = next(csv.DictReader(f))
            self.assertEqual(first["observed_months_12m"], "0")
            self.assertEqual(first["months_since_late"], "13")
            self.assertEqual(first["balance_change_3m"], "")
            self.assertEqual(first["note_rate_change_3m"], "")

    def test_observed_future_event_is_positive_but_already_delinquent_quarter_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            with raw.open(newline="") as f:
                rows = list(csv.reader(f))
            for row in rows[1:]:
                if row[0] == "test-loan" and row[1] in {"2023-04-01", "2023-06-01"}:
                    row[2], row[3] = "60-89 Days Delinquent", "Y"
            with raw.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            summary = prep.prepare(root)
            self.assertEqual(summary["splits"]["test"]["positives"], 1)
            self.assertEqual(summary["exclusions_in_processing_order"]["already_60plus_delinquent"], 1)
            with (root / "data/processed/test.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["label_reason"], "delinquency")
            self.assertNotIn("2023-06-30", [row["prediction_date"] for row in rows])

    def test_ambiguous_state_is_excluded_from_both_feature_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            with raw.open(newline="") as f:
                rows = list(csv.reader(f))
            extra = rows[1].copy()
            extra[0], extra[11] = "ambiguous-state", "Multiple Properties"
            rows.append(extra)
            with raw.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            summary = prep.prepare(root)
            self.assertEqual(summary["exclusions_in_processing_order"]["unusable_property_state"], 1)
            self.assertEqual(summary["splits"]["train"]["observations"], 1)

    def test_actual_refinanced_code_resolves_an_early_repayment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = self.write_inputs(root)
            with raw.open(newline="") as f:
                rows = list(csv.reader(f))
            for day in ["2017-12-01", "2018-01-01"]:
                extra = rows[1].copy()
                extra[0], extra[1] = "refinanced-loan", day
                if day == "2018-01-01":
                    extra[12], extra[13] = "Fully Paid, Refinanced", "2018-01-31"
                rows.append(extra)
            with raw.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            summary = prep.prepare(root)
            self.assertEqual(summary["splits"]["train"]["observations"], 2)
            with (root / "data/processed/train.csv").open(newline="") as f:
                refinanced = [row for row in csv.DictReader(f) if row["loan_id"] == "refinanced-loan"]
            self.assertEqual(refinanced[0]["label"], "0")
            self.assertEqual(refinanced[0]["label_reason"], "full_repayment")


if __name__ == "__main__":
    unittest.main()
