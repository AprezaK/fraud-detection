import pandas as pd
import pytest

from features import build_model_frame


def test_missing_account_gets_zero_chargebacks_and_warns():
    transactions = pd.DataFrame(
        {"transaction_id": [1, 2], "account_id": [100, 999],
         "amount_usd": [50.0, 50.0], "failed_logins_24h": [0, 0]}
    )
    accounts = pd.DataFrame({"account_id": [100], "prior_chargebacks": [2]})

    with pytest.warns(UserWarning, match="no matching account"):
        frame = build_model_frame(transactions, accounts)

    assert frame["prior_chargebacks"].tolist() == [2, 0]
