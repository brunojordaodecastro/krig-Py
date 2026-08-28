import numpy as np
import pandas as pd

from krigagem.preprocessing import clean_numeric_column, clean_numeric_values


# Generated independently with R 4.5.3 using R/02_limpeza.R.
RAW_VALUES = [
    "1.500,25",
    "1500,25",
    "R$ 1.500,25",
    " 1500 ",
    "1500.25",
    "1,500.25",
    "NA",
    "",
    "1,500",
    "1.500",
    "12.345",
    "1234.567",
    "1,2,3",
    "1.2.3",
    "-25,50",
    "+25",
    "--2",
    "1-2",
    "N/A",
    "NULL",
    "NaN",
    "abc",
    None,
]
EXPECTED_VALUES = np.asarray(
    [
        1500.25,
        1500.25,
        1500.25,
        1500,
        1500.25,
        1500.25,
        np.nan,
        np.nan,
        1500,
        1500,
        12345,
        1234.567,
        123,
        123,
        -25.5,
        25,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
    ]
)


def test_textual_numeric_cleaning_matches_r_reference() -> None:
    result = clean_numeric_values(pd.Series(RAW_VALUES, name="valor"))

    np.testing.assert_allclose(result.to_numpy(), EXPECTED_VALUES, rtol=0, atol=0, equal_nan=True)
    assert result.name == "valor"


def test_numeric_series_is_preserved_without_mutating_input() -> None:
    source = pd.Series([1, 2, 3], dtype="int64", name="valor")

    result = clean_numeric_values(source)
    result.iloc[0] = 99

    assert result.dtype == source.dtype
    assert source.tolist() == [1, 2, 3]


def test_boolean_values_are_not_treated_as_numeric_like_r() -> None:
    result = clean_numeric_values(pd.Series([True, False], dtype="bool"))

    assert result.isna().all()


def test_clean_column_keeps_original_values_and_input_unchanged() -> None:
    source = pd.DataFrame({"valor": ["1.500,25", "NA"], "id": [1, 2]})

    result = clean_numeric_column(source, "valor")

    assert source.columns.tolist() == ["valor", "id"]
    assert source["valor"].tolist() == ["1.500,25", "NA"]
    assert result["valor_original"].tolist() == ["1.500,25", "NA"]
    np.testing.assert_allclose(result["valor"], [1500.25, np.nan], equal_nan=True)
