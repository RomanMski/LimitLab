import pandas as pd
import pytest

from limitlab.data import FINANCIAL_COLUMNS, get_buyer_cases, upload_template, validate_financial_upload


def test_all_fictional_cases_balance_and_have_required_columns():
    for buyer in get_buyer_cases().values():
        frame = buyer["financials"]
        assert list(frame.columns) == FINANCIAL_COLUMNS
        gap = frame["total_assets"] - frame["total_liabilities"] - frame["equity"]
        assert gap.abs().max() < 1e-9
        assert frame["year"].is_monotonic_increasing


def test_upload_template_round_trips_validation():
    validated = validate_financial_upload(upload_template())
    pd.testing.assert_frame_equal(validated, upload_template())


def test_upload_rejects_unbalanced_statement():
    frame = upload_template()
    frame.loc[0, "equity"] += 2.0
    with pytest.raises(ValueError, match="does not balance"):
        validate_financial_upload(frame)


def test_upload_rejects_missing_column():
    frame = upload_template().drop(columns=["cash"])
    with pytest.raises(ValueError, match="These columns are missing"):
        validate_financial_upload(frame)
