from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


# A baseline transaction with no risk signals, used to test one rule at a time.
SAFE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 50,
    "velocity_24h": 1,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


def test_safe_transaction_scores_zero():
    assert score_transaction(SAFE_TX) == 0


def test_high_risk_device_adds_risk():
    assert score_transaction({**SAFE_TX, "device_risk_score": 85}) == 25
    assert score_transaction({**SAFE_TX, "device_risk_score": 50}) == 10


def test_riskier_device_never_scores_lower():
    medium = score_transaction({**SAFE_TX, "device_risk_score": 50})
    high = score_transaction({**SAFE_TX, "device_risk_score": 85})
    assert high > medium


def test_international_adds_risk():
    assert score_transaction({**SAFE_TX, "is_international": 1}) == 15


def test_high_velocity_adds_risk():
    assert score_transaction({**SAFE_TX, "velocity_24h": 8}) == 20
    assert score_transaction({**SAFE_TX, "velocity_24h": 4}) == 5


def test_prior_chargebacks_add_risk():
    assert score_transaction({**SAFE_TX, "prior_chargebacks": 3}) == 20
    assert score_transaction({**SAFE_TX, "prior_chargebacks": 1}) == 5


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
