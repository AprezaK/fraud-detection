import pytest

from risk_rules import label_risk, score_transaction


# A baseline transaction with no risk signals, used to test one rule at a time.
SAFE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


# --- Risk labels -----------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),  # medium starts exactly at 30
        (59, "medium"),
        (60, "high"),  # high starts exactly at 60
        (100, "high"),
    ],
)
def test_label_risk_thresholds(score, expected):
    assert label_risk(score) == expected


# --- Individual scoring rules ------------------------------------------------
# Each case changes one field on the safe baseline and checks the exact points
# added, including the values just below and at each threshold.

@pytest.mark.parametrize(
    "field, value, expected_points",
    [
        # Device risk: 40-69 adds 10, 70+ adds 25.
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        # International adds 15.
        ("is_international", 1, 15),
        # Amount: $500-999 adds 10, $1,000+ adds 25.
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        # Velocity: 3-5 adds 5, 6+ adds 20.
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        # Failed logins: 2-4 adds 10, 5+ adds 20.
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        # Prior chargebacks: 1 adds 5, 2+ adds 20.
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
    ],
)
def test_each_rule_adds_expected_points(field, value, expected_points):
    assert score_transaction({**SAFE_TX, field: value}) == expected_points


def test_safe_transaction_scores_zero():
    assert score_transaction(SAFE_TX) == 0


def test_large_amount_adds_risk():
    assert score_transaction({**SAFE_TX, "amount_usd": 1200}) == 25


@pytest.mark.parametrize(
    "field, lower, higher",
    [
        ("device_risk_score", 50, 85),
        ("amount_usd", 600, 1500),
        ("velocity_24h", 4, 8),
        ("failed_logins_24h", 3, 6),
        ("prior_chargebacks", 1, 3),
    ],
)
def test_more_risk_never_scores_lower(field, lower, higher):
    # Guards against rules being handled backwards for the riskiest tier.
    low_score = score_transaction({**SAFE_TX, field: lower})
    high_score = score_transaction({**SAFE_TX, field: higher})
    assert high_score > low_score


# --- Combined behaviour ------------------------------------------------------

def test_signals_add_up():
    tx = {**SAFE_TX, "is_international": 1, "amount_usd": 600, "velocity_24h": 4}
    assert score_transaction(tx) == 15 + 10 + 5


def test_score_is_capped_at_100():
    # Every signal at its highest tier adds up to 125 points.
    tx = {
        "device_risk_score": 90,
        "is_international": 1,
        "amount_usd": 5000,
        "velocity_24h": 10,
        "failed_logins_24h": 10,
        "prior_chargebacks": 5,
    }
    assert score_transaction(tx) == 100


def test_obvious_fraud_is_labelled_high():
    # Mirrors transaction 50011: confirmed fraud that used to score 0.
    tx = {
        "device_risk_score": 85,
        "is_international": 1,
        "amount_usd": 1400,
        "velocity_24h": 8,
        "failed_logins_24h": 7,
        "prior_chargebacks": 1,
    }
    assert label_risk(score_transaction(tx)) == "high"
