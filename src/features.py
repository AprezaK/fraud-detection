from __future__ import annotations

import warnings

import pandas as pd


def build_model_frame(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    df = transactions.merge(accounts, on="account_id", how="left")

    # Transactions whose account is not in the accounts file get no chargeback
    # history from the join. Make that explicit (0) and warn, rather than
    # letting empty values silently skip the chargeback rule.
    missing_accounts = df["prior_chargebacks"].isna().sum()
    if missing_accounts:
        warnings.warn(
            f"{missing_accounts} transaction(s) have no matching account; "
            "treating their prior chargebacks as 0. Review these accounts."
        )
    df["prior_chargebacks"] = df["prior_chargebacks"].fillna(0).astype(int)

    df["is_large_amount"] = (df["amount_usd"] >= 1000).astype(int)
    df["login_pressure"] = pd.cut(
        df["failed_logins_24h"],
        bins=[-1, 0, 2, 100],
        labels=["none", "low", "high"]
    )

    return df
