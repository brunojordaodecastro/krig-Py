import re

from kriging_pipeline.figures import write_semivariogram_svg


def test_semivariogram_uses_shared_axes_for_experimental_and_fit(tmp_path) -> None:
    output = tmp_path / "semivariograma.svg"
    write_semivariogram_svg(
        output,
        bin_centers=[1.0, 2.0],
        gamma_exp=[1.0, 2.0],
        gamma_fit=[1.0, 3.0],
        model_name="exponential",
        fit_distances=[1.0, 2.0],
        pairs_per_bin=[10, 100],
    )

    svg = output.read_text(encoding="utf-8")
    fit_points = re.search(r'<polyline[^>]+points="([^"]+)"', svg)
    first_circle = re.search(r'<circle cx="[^"]+" cy="([^"]+)"', svg)

    assert fit_points is not None
    assert first_circle is not None
    first_fit_y = float(fit_points.group(1).split()[0].split(",")[1])
    assert float(first_circle.group(1)) == first_fit_y
    assert "Ajuste teorico" in svg
