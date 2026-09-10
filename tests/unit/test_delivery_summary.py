from __future__ import annotations

import pandas as pd

from krigagem.workflow.automatic import build_delivery_parameter_summary


def test_delivery_parameter_summary_matches_quick_validation_csv_format(tmp_path) -> None:
    samples = pd.DataFrame(
        {
            "cd_mun": ["2704302", "2706448", "2704302"],
            "renda": [10, 20, 30],
        }
    )
    manifest = {
        "target_crs": "EPSG:32725",
        "diagnostics": {"valid_samples": 1728},
        "variogram": {
            "best_model": "spherical",
            "best_params": {
                "nugget": 0.0694703563522311,
                "sill": 0.463135709014874,
                "range": 2285.114743292074,
            },
            "fit_metrics": {
                "nugget_sill_ratio": 0.15,
                "sse": 2409.623739775554,
                "aic": 69.62783087920238,
            },
        },
        "cross_validation": {
            "best_model": "exponential",
            "rmse": 0.1111111111111111,
            "r2": 0.2222222222222222,
            "models": [
                {
                    "model": "spherical",
                    "rmse": 0.3293196865359886,
                    "r2": 0.7783668411012226,
                },
                {
                    "model": "exponential",
                    "rmse": 0.1111111111111111,
                    "r2": 0.2222222222222222,
                },
            ],
        },
    }

    path = build_delivery_parameter_summary(
        "AL_UF_COMPLETA",
        samples,
        manifest,
        tmp_path / "tabela_resumo_parametros_krigagem.csv",
    )

    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == (
        "Grupo;UF;Municípios;Modelo;Efeito pepita (C0);Patamar (C0+C);Alcance (m);"
        "Significância C0/patamar;SSE;AIC;RMSE CV;R² CV;CRS;Amostras"
    )
    assert lines[1] == (
        "AL_UF_COMPLETA;AL;2;spherical;0,069470;0,463136;2285,115;"
        "0,150;2409,624;69,628;0,329320;0,778367;EPSG:32725;1728"
    )
