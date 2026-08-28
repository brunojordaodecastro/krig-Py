import json

from krigagem.cli import main


def test_check_config_reports_operational_summary(capsys) -> None:
    exit_code = main(["check-config"])
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output == {
        "status": "ok",
        "fase": 8,
        "crs_metrico_obrigatorio": True,
        "modelos_variograma": ["Exp", "Sph", "Gau"],
        "resolucao_m": 50.0,
        "tamanho_bloco": 10000,
        "adaptar_hardware": True,
        "max_workers": 8,
        "nodata": -99999.0,
    }
