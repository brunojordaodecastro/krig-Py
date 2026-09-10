from pathlib import Path
import inspect
import runpy

from shiny import App

from krigagem.ui.app import _cutoff_fraction


PYTHON_ROOT = Path(__file__).resolve().parents[2]


def test_shiny_app_imports_with_expected_navigation_and_outputs() -> None:
    namespace = runpy.run_path(PYTHON_ROOT / "apps" / "app.py")
    app = namespace["app"]
    html = str(namespace["app_ui"])
    server_source = inspect.getsource(namespace["server"])
    queue_source = (
        PYTHON_ROOT / "src" / "krigagem" / "ui" / "processing_queue.py"
    ).read_text(encoding="utf-8")
    styles = (
        PYTHON_ROOT / "src" / "krigagem" / "ui" / "www" / "styles.css"
    ).read_text(encoding="utf-8")
    layout_source = (
        PYTHON_ROOT / "src" / "krigagem" / "ui" / "layout.py"
    ).read_text(encoding="utf-8")
    logo = PYTHON_ROOT / "src" / "krigagem" / "ui" / "www" / "logo-lab-fsg-white.png"

    assert isinstance(app, App)
    assert app._static_assets
    assert logo.is_file()
    assert "Selecione o fluxo de execucao" in html
    assert "Krigagem" in html
    assert "App de Krigagem" not in html
    assert "logo-lab-fsg-white.png" in html
    assert "brand-mark" not in html
    assert "Execucao automatica" in html
    assert "landing_flow_choice" in layout_source
    assert "openConfigureTab" in layout_source
    assert "Defina entre a configuracao detalhada" not in html
    assert "Nucleo geoestatistico validado" not in html
    assert "Configuracao passo a passo" not in html
    assert "sample_files" in html
    assert "use_ibge_mask" in html
    assert "ibge_code_column" in html
    assert "ibge_municipalities" not in html
    assert "input.use_ibge_mask" in html
    assert html.find('id="nmin"') < html.find('id="nmax"') < html.find('id="block_size"')
    assert 'class="two-fields"' not in html[
        html.find('id="nmin"') : html.find('id="block_size"')
    ]
    assert "Fila de Processamento" in html
    assert "queue_table" in html
    assert "output_data_frame(\"queue_table\")" not in html
    assert "queue_selection_summary" in html
    assert "stage_timeline" in html
    assert "execution_progress" in html
    assert "variogram_test_control" in html
    assert "variogram_test_result" in html
    assert "Teste do semivariograma" in html
    assert "variogram-preview-card" in html
    assert "1/10 da maior distancia" in html
    assert ">Outra<" in html
    assert "Valor manual da distancia maxima (m)" in html
    assert 'id="manual_max_distance"' in html
    assert "Passo (metros)" in html
    assert 'id="lag_size"' in html
    assert 'id="max_distance"' not in html
    assert "Distancia maxima (metros)" not in html
    assert "variogram_plot" in server_source
    assert "download_actions" in html
    assert "download_package" in server_source
    assert "download_selected_packages" in server_source
    assert "remove_selected_jobs" in server_source
    assert "test_variogram" in server_source
    assert "preview_semivariogram" in server_source
    assert "_refresh_semivariogram_from_manual_parameters" in server_source
    assert "await asyncio.sleep(0.5)" in server_source
    assert "variogram-chart-wrap" in server_source
    assert 'flow_mode_state.set(mode)' in server_source
    assert 'request_revision != semivariogram_state["revision"]' in server_source
    assert '"Modelos testados"' in server_source
    assert '"Corte selecionado"' in server_source
    assert '"Tamanho do passo"' in server_source
    assert "@render.plot" in server_source
    assert "variogram_step_m=lag_size" in server_source
    assert "variogram_max_distance_m=max_distance" in server_source
    assert "input.manual_max_distance" in server_source
    assert "def _selected_max_distance" in server_source
    assert "_cutoff_fraction(input.cutoff_method())" in server_source
    assert "Travado entre 0.10 e 0.15" not in server_source
    assert "def _apply_landing_flow" in server_source
    assert "input.landing_flow_choice" in server_source
    assert "reactive.extended_task" in server_source
    assert "update_navset" in server_source
    assert "update_navs(" not in server_source
    startup_source = server_source.split("session.on_ended(_end_session)", 1)[0]
    assert "geopandas" not in startup_source
    assert "pandas" not in startup_source
    assert "start_engine_warmup" not in startup_source
    assert server_source.find("def _open_auto") < server_source.find("read_spatial_data")
    assert server_source.find("def _open_guided") < server_source.find("read_spatial_data")
    assert "asyncio.to_thread" in server_source
    assert "create_queue_job" in server_source
    assert "execute_queue_job" in server_source
    assert "build_ibge_municipal_mask" in server_source
    assert "extract_ibge_codes" in server_source
    assert "load_municipality_choices" not in server_source
    assert "active_job_id.get() != job_id" in server_source
    assert "active_job_live.set(current.update_progress" in server_source
    assert "_replace_queue_job(current.update_progress" not in server_source
    assert "reactive.invalidate_later" not in server_source
    assert "compact_result_and_cleanup" in queue_source
    assert "gc.collect()" in queue_source
    assert "from krigagem.delivery import FinalPackage" not in queue_source.split("if TYPE_CHECKING", 1)[0]
    assert "copy_staged_upload" not in queue_source.split("def create_queue_job", 1)[0]
    assert "queue_select_all" in server_source
    assert "queue_select_" in server_source
    assert "selected_download_busy" in server_source
    assert "package_download_busy" in server_source
    assert 'download_locks = {"selected": False, "package": False}' in server_source
    assert "disabled=preparing" in server_source
    assert "selection_mode=\"row\"" not in server_source
    assert "queue_table_scroll" in server_source
    assert "krigagem.queue.scrollTop" in layout_source
    assert "syncSelectAll" in layout_source
    assert "package_selected_queue_results" in queue_source
    assert "remove_queue_jobs" in queue_source
    assert "--navy-950" in styles
    assert ".brand-logo" in styles
    assert ".queue-table-wrap" in styles
    assert ".queue-select-cell" in styles
    assert "tr:has(.queue-select-cell input:checked)" in styles
    assert ".queue-actions" in styles
    assert ".variogram-test-button" in styles
    assert ".variogram-preview-card" in styles
    assert ".variogram-chart" in styles
    assert ".execution-progress-track" in styles
    assert ".queue-progress-fill" in styles
    assert "#queue_eta_panel.recalculating" in styles
    assert "#stage_timeline.recalculating" in styles
    assert "@media (max-width: 780px)" in styles


def test_cutoff_selector_fractions_define_the_maximum_distance() -> None:
    assert _cutoff_fraction("auto") == 1 / 3
    assert _cutoff_fraction("1/2") == 1 / 2
    assert _cutoff_fraction("1/3") == 1 / 3
    assert _cutoff_fraction("1/4") == 1 / 4
    assert _cutoff_fraction("1/5") == 1 / 5
    assert _cutoff_fraction("1/6") == 1 / 6
    assert _cutoff_fraction("1/7") == 1 / 7
    assert _cutoff_fraction("1/8") == 1 / 8
    assert _cutoff_fraction("1/9") == 1 / 9
    assert _cutoff_fraction("1/10") == 1 / 10
