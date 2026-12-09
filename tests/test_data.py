"""Sanity checks on the input files, so metrics are built on trustworthy data."""

import pytest

from analyze_fraud import load_inputs


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_ids_are_unique(inputs):
    accounts, transactions, _ = inputs
    assert accounts["account_id"].is_unique
    assert transactions["transaction_id"].is_unique


def test_every_transaction_has_a_known_account(inputs):
    accounts, transactions, _ = inputs
    assert transactions["account_id"].isin(accounts["account_id"]).all()


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    in_file = transactions["transaction_id"].isin(chargebacks["transaction_id"]).astype(int)
    assert (transactions["chargeback_within_60d"] == in_file).all()


def test_loss_never_exceeds_transaction_amount(inputs):
    _, transactions, chargebacks = inputs
    merged = chargebacks.merge(transactions, on="transaction_id")
    assert (merged["loss_amount_usd"] > 0).all()
    assert (merged["loss_amount_usd"] <= merged["amount_usd"]).all()


def test_scoring_inputs_are_in_valid_ranges(inputs):
    accounts, transactions, _ = inputs
    assert transactions["amount_usd"].gt(0).all()
    assert transactions["device_risk_score"].between(0, 100).all()
    assert transactions["is_international"].isin([0, 1]).all()
    assert transactions["velocity_24h"].ge(0).all()
    assert transactions["failed_logins_24h"].ge(0).all()
    assert accounts["prior_chargebacks"].ge(0).all()
