import numpy as np
import pandas as pd
import pytest

from krigagem.diagnostics import (
    diagnose_variable,
    prepare_kriging_variable,
    valid_transformations,
)
from krigagem.domain import Transformation


def test_variable_diagnostic_flags_outliers_without_removing_samples() -> None:
    samples = pd.DataFrame({"valor": [1.0, 2.0, 3.0, 4.0, 100.0, np.nan]})

    result = diagnose_variable(samples, "valor")
    summary = result.summary.iloc[0]

    assert "possivel_outlier" not in samples
    assert result.samples["possivel_outlier"].tolist() == [False, False, False, False, True, False]
    assert (summary["n_total"], summary["n_validos"], summary["n_na"]) == (6, 5, 1)
    assert summary["n_possiveis_outliers"] == 1
    assert result.alerts == (
        "A variavel possui valores ausentes.",
        "Foram identificados possiveis outliers pelo criterio IQR.",
        "A variavel apresenta coeficiente de variacao elevado.",
        "A variavel possui menos de 30 amostras validas; o ajuste geoestatistico pode ser instavel.",
    )


def test_valid_transformations_follow_value_domain() -> None:
    assert valid_transformations([1, 2, 3]) == (
        Transformation.ORIGINAL,
        Transformation.LOG,
        Transformation.LOG1P,
    )
    assert valid_transformations([0, 1, 2]) == (
        Transformation.ORIGINAL,
        Transformation.LOG1P,
    )
    assert valid_transformations([-1, 0, 2]) == (Transformation.ORIGINAL,)


def test_preparation_builds_all_available_versions_and_selects_one() -> None:
    samples = pd.DataFrame({"valor": [1.0, 2.0, 4.0, np.nan]})

    result = prepare_kriging_variable(samples, "valor", "log")

    assert "valor_modelo" not in samples
    assert result.available_versions["transformacao"].tolist() == ["original", "log", "log1p"]
    np.testing.assert_allclose(
        result.samples["valor_modelo"],
        [0, np.log(2), np.log(4), np.nan],
        equal_nan=True,
    )
    assert result.summary.iloc[0].to_dict() == {
        "variavel_original": "valor",
        "transformacao_usada": "log",
        "coluna_modelagem": "valor_modelo",
        "n_validos": 3,
        "n_na": 1,
        "n_zero": 0,
        "n_negativos": 0,
    }


def test_log_is_blocked_with_zero_and_log1p_reports_it() -> None:
    samples = pd.DataFrame({"valor": [0.0, 1.0, 2.0]})

    with pytest.raises(ValueError, match="log com valores zero ou negativos"):
        prepare_kriging_variable(samples, "valor", "log")

    result = prepare_kriging_variable(samples, "valor", "log1p")
    np.testing.assert_allclose(result.samples["valor_modelo"], np.log1p([0, 1, 2]))
    assert result.alerts == ("Transformacao log1p aplicada com valores zero presentes.",)


def test_variable_diagnostic_rejects_invalid_columns() -> None:
    with pytest.raises(TypeError, match="nao e numerica"):
        diagnose_variable(pd.DataFrame({"valor": ["1", "2"]}), "valor")
    with pytest.raises(ValueError, match="valores validos suficientes"):
        diagnose_variable(pd.DataFrame({"valor": [1.0, np.nan]}), "valor")
