import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results
from risk_rules import label_risk


def summary_row(summary: pd.DataFrame, label: str) -> pd.Series:
    rows = summary[summary["risk_label"] == label]
    assert len(rows) == 1, f"expected one '{label}' row in the summary"
    return rows.iloc[0]


# --- Summary metrics on small, hand-checked data -----------------------------

@pytest.fixture
def small_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount_usd": [100.0, 300.0, 50.0, 25.0, 25.0],
            "risk_label": ["high", "high", "medium", "low", "low"],
        }
    )


def test_summary_metrics_match_hand_calculation(small_scored):
    chargebacks = pd.DataFrame({"transaction_id": [1, 4]})

    summary = summarize_results(small_scored, chargebacks)

    high = summary_row(summary, "high")
    assert high["transactions"] == 2
    assert high["total_amount_usd"] == pytest.approx(400.0)
    assert high["avg_amount_usd"] == pytest.approx(200.0)
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == pytest.approx(0.5)

    medium = summary_row(summary, "medium")
    assert medium["transactions"] == 1
    assert medium["chargebacks"] == 0
    assert medium["chargeback_rate"] == pytest.approx(0.0)

    low = summary_row(summary, "low")
    assert low["transactions"] == 2
    assert low["total_amount_usd"] == pytest.approx(50.0)
    assert low["chargebacks"] == 1
    assert low["chargeback_rate"] == pytest.approx(0.5)


def test_duplicate_chargeback_records_are_counted_once(small_scored):
    # One transaction disputed twice must still count as one fraud case.
    chargebacks = pd.DataFrame({"transaction_id": [1, 1]})

    summary = summarize_results(small_scored, chargebacks)

    high = summary_row(summary, "high")
    assert high["chargebacks"] == 1
    assert high["chargeback_rate"] == pytest.approx(0.5)


def test_chargebacks_for_unknown_transactions_do_not_inflate_counts(small_scored):
    chargebacks = pd.DataFrame({"transaction_id": [999]})

    summary = summarize_results(small_scored, chargebacks)

    assert summary["chargebacks"].sum() == 0


def test_no_chargebacks_gives_zero_rates(small_scored):
    chargebacks = pd.DataFrame({"transaction_id": pd.Series([], dtype=int)})

    summary = summarize_results(small_scored, chargebacks)

    assert (summary["chargebacks"] == 0).all()
    assert (summary["chargeback_rate"] == 0).all()


# --- End-to-end checks on the real data --------------------------------------

@pytest.fixture(scope="module")
def real_results():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)
    return transactions, chargebacks, scored, summary


def test_every_transaction_is_scored_once(real_results):
    transactions, _, scored, _ = real_results
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_scores_are_in_range_and_labels_match(real_results):
    _, _, scored, _ = real_results
    assert scored["risk_score"].between(0, 100).all()
    assert (scored["risk_label"] == scored["risk_score"].apply(label_risk)).all()


def test_summary_reconciles_to_source_data(real_results):
    transactions, chargebacks, _, summary = real_results
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["chargeback_rate"].between(0, 1).all()
    assert (summary["avg_amount_usd"] * summary["transactions"]).to_numpy() == pytest.approx(
        summary["total_amount_usd"].to_numpy()
    )


def test_known_fraud_is_caught(real_results):
    # Business check: confirmed fraud should land in high risk, never low.
    _, chargebacks, scored, summary = real_results
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]

    assert (fraud["risk_label"] != "low").all()
    assert (fraud["risk_label"] == "high").sum() == 7

    high = summary_row(summary, "high")
    assert high["chargeback_rate"] == pytest.approx(1.0)
    assert summary_row(summary, "low")["chargebacks"] == 0
