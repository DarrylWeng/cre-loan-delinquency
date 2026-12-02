import calendar
import csv
import json
import math
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date
from itertools import groupby
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOAN_FILE = "data/raw/fannie_mae/FNMA_MF_Loan_Performance_Data_202606.csv"
FEMA_FILE = "data/raw/fema/DisasterDeclarationsSummaries.csv"
SOURCE_LAST_MONTH = 2026 * 12 + 5
LATEST_PREDICTION = date(2025, 6, 30)
SPLITS = {
    "train": (date(2000, 1, 1), date(2017, 12, 31)),
    "dev": (date(2019, 1, 1), date(2021, 12, 31)),
    "test": (date(2023, 1, 1), LATEST_PREDICTION),
}
LATE = "30-59 Days Delinquent"
HEALTHY = {"Current", LATE}
DELINQUENT = {"60-89 Days Delinquent", "90+ Days Delinquent"}
FULL_REPAYMENT = {"Fully Paid, Matured", "Fully Paid, Prepaid", "Fully Paid, Refinanced"}
STATES = set((
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
    "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY AS GU MP PR VI"
).split())
LOAN_FEATURES = ["payment_30_59", "balance", "note_rate", "loan_age_months",
                 "remaining_term_months", "acquisition_ltv", "underwritten_dscr", "property_state"]
FEMA_FEATURES = ["disasters_12m", "disaster_last_3m", "months_since_disaster"]
PAYMENT_HISTORY_FEATURES = ["observed_months_12m", "late_30_59_months_12m",
                            "late_60plus_months_12m", "months_since_late"]
LOAN_CHANGE_FEATURES = ["balance_change_3m", "note_rate_change_3m"]
HISTORY_FEATURES = PAYMENT_HISTORY_FEATURES + LOAN_CHANGE_FEATURES
FEATURES = LOAN_FEATURES + FEMA_FEATURES + HISTORY_FEATURES
COLUMNS = ["loan_id", "prediction_date", "label", "label_reason"] + FEATURES
REQUIRED = ["Loan Number", "Reporting Period Date", "Loan Payment Status", "SDQ Indicator",
            "UPB - Current", "Note Rate", "Note Date", "Acquisition Date", "Maturity Date - Current",
            "Loan Acquisition LTV", "Underwritten DSCR", "Property State",
            "Liquidation/Prepayment Code", "Liquidation/Prepayment Date"]


def month_end(month):
    year, zero_month = divmod(month, 12)
    return date(year, zero_month + 1, calendar.monthrange(year, zero_month + 1)[1])


def month_number(day):
    return day.year * 12 + day.month - 1


def split_for(day):
    return next((name for name, (start, end) in SPLITS.items() if start <= day <= end), None)


def outcome_label(month, history, paid_off):
    future = range(month + 1, month + 13)
    if any(history.get(m) in DELINQUENT for m in future):
        return 1, "delinquency"
    if all(history.get(m) in HEALTHY for m in future):
        return 0, "complete_followup"
    if paid_off and month_end(month) < paid_off <= month_end(month + 12):
        payoff_month = month_number(paid_off)
        if max(history, default=month) <= payoff_month and all(
            history.get(m) in HEALTHY for m in range(month + 1, payoff_month)
        ):
            return 0, "full_repayment"
    return None, "incomplete_followup"


def load_fema(path):
    declarations = {}
    rows = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"disasterNumber", "state", "declarationDate", "declarationType", "incidentType"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing FEMA columns")
        for row in reader:
            rows += 1
            if None in row or None in row.values():
                raise ValueError("Malformed FEMA row")
            key = row["disasterNumber"], row["state"]
            value = (date.fromisoformat(row["declarationDate"][:10]), row["declarationType"], row["incidentType"])
            if key in declarations and declarations[key] != value:
                raise ValueError(f"Conflicting FEMA declaration metadata: {key}")
            declarations[key] = value
    events = defaultdict(list)
    for (_, state), (day, declaration_type, incident_type) in declarations.items():
        if declaration_type == "DR" and incident_type in {"Hurricane", "Flood", "Severe Storm", "Fire"}:
            events[state].append(day)
    for dates in events.values():
        dates.sort()
    return dict(events), {"raw_rows": rows, "qualifying_declarations": sum(map(len, events.values()))}


def disaster_features(events, state, day):
    dates = events.get(state, [])
    right = bisect_right(dates, day)
    year_ago = month_end(month_number(day) - 12)
    quarter_ago = month_end(month_number(day) - 3)
    count = right - bisect_right(dates, year_ago)
    recent = int(right > bisect_right(dates, quarter_ago))
    elapsed = min(12.0, (day - dates[right - 1]).days / 30.4375) if right else 12.0
    return count, recent, round(elapsed, 6)


def number(value):
    if not value.strip():
        return ""
    result = float(value.replace("$", "").replace(",", ""))
    if not math.isfinite(result):
        raise ValueError(f"Non-finite numeric feature: {value!r}")
    return result


def history_features(month, start, monthly, ix, balance, rate):
    lookback = range(month - 1, max(month - 12, start) - 1, -1)
    statuses = [monthly[m][ix["Loan Payment Status"]] if m in monthly else None for m in lookback]
    since_late = next((lag for lag, status in enumerate(statuses, 1)
                       if status in DELINQUENT or status == LATE), 13)
    prior = monthly.get(month - 3) if month - 3 >= start else None
    old_balance = number(prior[ix["UPB - Current"]]) if prior else ""
    old_rate = number(prior[ix["Note Rate"]]) if prior else ""
    return [
        len(statuses) - statuses.count(None),
        statuses.count(LATE),
        sum(status in DELINQUENT for status in statuses),
        since_late,
        balance / old_balance - 1 if old_balance != "" and old_balance > 0 else "",
        rate - old_rate if rate != "" and old_rate != "" else "",
    ]


def prepare(root=ROOT):
    root = Path(root)
    events, fema_stats = load_fema(root / FEMA_FILE)
    counters = Counter()
    excluded = Counter()
    terminal_codes = Counter()
    missing = {split: Counter() for split in SPLITS}
    labels = {split: Counter() for split in SPLITS}
    reasons = {split: Counter() for split in SPLITS}
    loans = {split: set() for split in SPLITS}
    dates = {split: Counter() for split in SPLITS}
    seen_loans = set()
    first_month, last_month = SOURCE_LAST_MONTH, 0
    data_dir = root / "data"
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=data_dir) as temporary:
        staging = Path(temporary)
        with ExitStack() as stack:
            writers = {}
            for split in SPLITS:
                f = stack.enter_context((staging / f"{split}.csv").open("w", newline=""))
                writers[split] = csv.writer(f)
                writers[split].writerow(COLUMNS)
            source = stack.enter_context((root / LOAN_FILE).open(encoding="utf-8-sig", newline=""))
            reader = csv.reader(source)
            header = next(reader)
            if not set(REQUIRED).issubset(header) or len(set(header)) != len(header):
                raise ValueError("Missing or duplicate loan columns")
            ix = {name: header.index(name) for name in REQUIRED}
            for loan, block in groupby(reader, key=lambda row: row[ix["Loan Number"]]):
                if not loan or loan in seen_loans:
                    raise ValueError("Loan IDs must be nonempty and stored in contiguous groups")
                seen_loans.add(loan)
                monthly = {}
                terminal_dates = set()
                payoff_dates = set()
                for row in block:
                    counters["raw_rows"] += 1
                    if len(row) != len(header):
                        raise ValueError(f"Malformed row for loan {loan}")
                    day = date.fromisoformat(row[ix["Reporting Period Date"]])
                    if day.day != 1:
                        raise ValueError("Reporting dates must identify a month using its first day")
                    month = month_number(day)
                    first_month, last_month = min(first_month, month), max(last_month, month)
                    if month in monthly:
                        if monthly[month] != row:
                            raise ValueError(f"Conflicting loan/month records: {loan}, {day}")
                        counters["exact_duplicates_removed"] += 1
                        continue
                    status = row[ix["Loan Payment Status"]]
                    if status not in HEALTHY | DELINQUENT:
                        raise ValueError(f"Unknown payment status: {status!r}")
                    if row[ix["SDQ Indicator"]] != ("Y" if status in DELINQUENT else "N"):
                        raise ValueError(f"Payment status disagrees with SDQ: {loan}, {day}")
                    monthly[month] = row
                    code, terminal = row[ix["Liquidation/Prepayment Code"]], row[ix["Liquidation/Prepayment Date"]]
                    if bool(code) != bool(terminal):
                        raise ValueError(f"Incomplete terminal-event metadata: {loan}")
                    if terminal:
                        terminal_codes[code] += 1
                        terminal = date.fromisoformat(terminal)
                        terminal_dates.add(terminal)
                        if code in FULL_REPAYMENT:
                            payoff_dates.add(terminal)
                if len(terminal_dates) > 1:
                    raise ValueError(f"Multiple terminal dates need investigation: {loan}")
                closed = min(terminal_dates, default=None)
                paid_off = next(iter(payoff_dates), None)
                history = {m: row[ix["Loan Payment Status"]] for m, row in monthly.items()}
                for month, row in sorted(monthly.items()):
                    if month % 3 != 2:
                        continue
                    counters["quarter_end_candidates"] += 1
                    day = month_end(month)
                    status = row[ix["Loan Payment Status"]]
                    state = row[ix["Property State"]]
                    if day > LATEST_PREDICTION:
                        excluded["after_complete_calendar_horizon"] += 1
                        continue
                    if status in DELINQUENT:
                        excluded["already_60plus_delinquent"] += 1
                        continue
                    if state not in STATES:
                        excluded["unusable_property_state"] += 1
                        continue
                    balance = number(row[ix["UPB - Current"]])
                    if balance == "" or balance <= 0:
                        excluded["missing_or_nonpositive_balance"] += 1
                        continue
                    note, acquisition = row[ix["Note Date"]], row[ix["Acquisition Date"]]
                    if not note or not acquisition:
                        excluded["missing_start_date"] += 1
                        continue
                    note, acquisition = date.fromisoformat(note), date.fromisoformat(acquisition)
                    start = max(note, acquisition)
                    if start > day:
                        excluded["before_note_or_acquisition"] += 1
                        continue
                    if closed and closed <= day:
                        excluded["already_terminated"] += 1
                        continue
                    split = split_for(day)
                    if split is None:
                        excluded["between_split_periods"] += 1
                        continue
                    label, reason = outcome_label(month, history, paid_off)
                    if label is None:
                        excluded[reason] += 1
                        continue
                    maturity = row[ix["Maturity Date - Current"]]
                    remaining = month_number(date.fromisoformat(maturity)) - month if maturity else ""
                    rate = number(row[ix["Note Rate"]])
                    loan_features = [int(status == LATE), balance, rate, month - month_number(note), remaining,
                                     number(row[ix["Loan Acquisition LTV"]]), number(row[ix["Underwritten DSCR"]]), state]
                    features = loan_features + list(disaster_features(events, state, day))
                    features += history_features(month, month_number(start), monthly, ix, balance, rate)
                    writers[split].writerow([loan, day.isoformat(), label, reason] + features)
                    labels[split][label] += 1
                    reasons[split][reason] += 1
                    loans[split].add(loan)
                    dates[split][day.isoformat()] += 1
                    missing[split].update(name for name, value in zip(FEATURES, features) if value == "")
                if len(seen_loans) % 10000 == 0:
                    print(f"Prepared {len(seen_loans):,} loan histories", flush=True)
        if last_month != SOURCE_LAST_MONTH:
            raise ValueError("Source endpoint differs from June 2026; review the prediction cutoff")
        split_stats = {}
        for split in SPLITS:
            count = sum(labels[split].values())
            if not count:
                raise ValueError(f"No eligible observations in {split}")
            split_stats[split] = {
                "observations": count, "unique_loans": len(loans[split]),
                "positives": labels[split][1], "negatives": labels[split][0],
                "positive_rate": labels[split][1] / count,
                "first_prediction": min(dates[split]), "last_prediction": max(dates[split]),
                "label_reasons": dict(reasons[split]), "missing_features": dict(missing[split]),
                "observations_by_quarter": dict(sorted(dates[split].items())),
            }
        accepted = sum(item["observations"] for item in split_stats.values())
        if accepted + sum(excluded.values()) != counters["quarter_end_candidates"]:
            raise AssertionError("Candidate counts do not reconcile")
        for earlier, later in [("train", "dev"), ("dev", "test")]:
            last = date.fromisoformat(split_stats[earlier]["last_prediction"])
            first = date.fromisoformat(split_stats[later]["first_prediction"])
            if month_end(month_number(last) + 12) >= first:
                raise AssertionError("Outcome windows cross split boundaries")
        summary = {
            **dict(counters), "unique_source_loans": len(seen_loans),
            "source_reporting_months": [month_end(first_month).isoformat(), month_end(last_month).isoformat()],
            "source_files": {p: (root / p).stat().st_size for p in [LOAN_FILE, FEMA_FILE]},
            "terminal_record_codes": dict(terminal_codes),
            "loan_features": LOAN_FEATURES, "fema_features": FEMA_FEATURES, "history_features": HISTORY_FEATURES,
            "metadata_columns": ["loan_id", "prediction_date", "label_reason"],
            "fema": fema_stats, "exclusions_in_processing_order": dict(excluded), "splits": split_stats,
            "loans_shared_between_splits": {
                f"{a}_{b}": len(loans[a] & loans[b]) for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            },
        }
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        output = data_dir / "processed"
        output.mkdir(exist_ok=True)
        for path in staging.iterdir():
            path.replace(output / path.name)
    return summary


if __name__ == "__main__":
    result = prepare()
    for name, stats in result["splits"].items():
        print(f"{name}: {stats['observations']:,} observations, {stats['positives']:,} positive ({stats['positive_rate']:.3%})")
