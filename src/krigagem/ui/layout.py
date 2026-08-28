from __future__ import annotations

from pathlib import Path
from typing import Any

from shiny import ui

from krigagem.config import load_config


APP_ROOT = Path(__file__).resolve().parent
BASE_CONFIG = load_config()
VECTOR_ACCEPT = [".gpkg", ".geojson", ".shp", ".dbf", ".shx", ".prj", ".cpg"]
MASK_ACCEPT = VECTOR_ACCEPT + [".tif", ".tiff", ".img", ".vrt"]
STAGE_NAMES = (
    "Preparacao", "Diagnostico", "Moran", "Semivariograma", "Ajustes",
    "Validacao cruzada", "Krigagem", "Escala original", "Residuos",
    "Raster e mascara", "Consolidacao", "Relatorio", "Pacote final",
)


def _eyebrow(text: str) -> Any:
    return ui.span(text, class_="eyebrow")


def _metric(label: str, value: Any, detail: str = "") -> Any:
    return ui.div(
        ui.span(label, class_="metric-label"),
        ui.strong(str(value), class_="metric-value"),
        ui.span(detail, class_="metric-detail") if detail else None,
        class_="metric-card",
    )


def _status_panel(title: str, text: str, state: str = "pending") -> Any:
    return ui.div(
        ui.div(ui.span(class_=f"status-dot status-dot-{state}"), ui.strong(title)),
        ui.p(text),
        class_=f"status-panel status-panel-{state}",
    )


def _landing_page() -> Any:
    return ui.div(
        ui.div(
            _eyebrow("INICIO / MOTOR PYTHON"),
            ui.h1("Selecione o fluxo de execucao"),
            class_="hero-copy reveal reveal-1",
        ),
        ui.div(
            ui.div(
                ui.span("01", class_="mode-number"),
                ui.div(class_="mode-symbol mode-symbol-guided"),
                ui.h2("Passo a passo"),
                ui.p(
                    "Revise os parametros tecnicos antes da execucao. Indicado para "
                    "estudo do modelo, ajustes e conferencia metodologica."
                ),
                ui.input_action_button(
                    "open_guided",
                    "Abrir configuracao detalhada",
                    class_="btn mode-button mode-button-secondary",
                ),
                class_="mode-card mode-card-guided reveal reveal-2",
            ),
            ui.div(
                ui.span("02", class_="mode-number"),
                ui.div(class_="mode-symbol mode-symbol-auto"),
                ui.h2("Execucao automatica"),
                ui.p(
                    "Carregue os dados, confirme poucas informacoes e deixe o app "
                    "registrar cada decisao tecnica do fluxo."
                ),
                ui.input_action_button(
                    "open_auto",
                    "Configurar execucao automatica",
                    class_="btn mode-button mode-button-primary",
                ),
                class_="mode-card mode-card-auto reveal reveal-3",
            ),
            class_="mode-grid",
        ),
        ui.div(
            ui.div(ui.span("13", class_="rail-number"), ui.span("etapas auditadas")),
            ui.div(ui.span("50 m", class_="rail-number"), ui.span("grade padrao")),
            ui.div(ui.span("Exp / Sph / Gau", class_="rail-number"), ui.span("modelos comparados")),
            class_="fact-rail reveal reveal-4",
        ),
        class_="page-shell landing-shell",
    )


def _advanced_controls() -> Any:
    return ui.accordion(
        ui.accordion_panel(
            "Decisoes estatisticas",
            ui.input_select(
                "transformation",
                "Preferencia de transformacao",
                {
                    "original": "Original",
                    "log": "Log, com fallback seguro",
                    "log1p": "Log1p, com fallback seguro",
                },
                selected=BASE_CONFIG.automatic_flow.preferred_transformation.value,
            ),
            ui.input_select(
                "moran_k",
                "Numero de vizinhos de Moran",
                {
                    "auto": "Menor k que conecta a rede",
                    **{str(value): str(value) for value in BASE_CONFIG.automatic_flow.moran_k_candidates},
                },
                selected="auto",
            ),
            ui.input_select(
                "cutoff_method",
                "Distancia maxima do semivariograma",
                {
                    "auto": "Automatica do motor original",
                    "terco": "1/3 da maior distancia",
                    "metade": "1/2 da maior distancia",
                },
                selected=BASE_CONFIG.automatic_flow.default_cutoff,
            ),
            ui.input_checkbox(
                "suggested_classes",
                "Usar numero de classes sugerido",
                value=BASE_CONFIG.automatic_flow.use_suggested_classes,
            ),
            ui.panel_conditional(
                "!input.suggested_classes",
                ui.input_numeric(
                    "class_count",
                    "Numero de classes",
                    BASE_CONFIG.variogram_classes,
                    min=5,
                    max=BASE_CONFIG.automatic_flow.class_limit,
                ),
            ),
            ui.input_checkbox_group(
                "models",
                "Modelos avaliados",
                {"Exp": "Exponencial", "Sph": "Esferico", "Gau": "Gaussiano"},
                selected=[model.value for model in BASE_CONFIG.automatic_flow.models],
            ),
            value="statistics",
        ),
        ui.accordion_panel(
            "Area e processamento",
            ui.input_numeric(
                "buffer_m",
                "Buffer operacional (m)",
                BASE_CONFIG.buffer_m,
                min=1,
                step=100,
            ),
            ui.input_numeric(
                "folds",
                "Folds da validacao cruzada",
                BASE_CONFIG.cross_validation.folds,
                min=3,
                max=10,
            ),
            ui.input_numeric(
                "nmin", "Minimo de vizinhos", BASE_CONFIG.kriging.nmin, min=1
            ),
            ui.input_numeric(
                "nmax", "Maximo de vizinhos", BASE_CONFIG.kriging.nmax, min=1
            ),
            ui.input_numeric(
                "block_size",
                "Celulas base por bloco",
                BASE_CONFIG.kriging.block_size,
                min=100,
                step=1000,
            ),
            value="processing",
        ),
        id="advanced_settings",
        open=False,
        class_="advanced-accordion",
    )


def _configuration_page() -> Any:
    return ui.div(
        ui.div(
            ui.output_ui("configuration_intro"),
            ui.div(
                ui.span("Fluxo selecionado", class_="segmented-label"),
                ui.input_radio_buttons(
                    "flow_mode",
                    None,
                    {"automatic": "Automatico", "guided": "Passo a passo"},
                    selected="automatic",
                    inline=True,
                ),
                class_="flow-segmented",
            ),
            class_="page-heading-row reveal reveal-1",
        ),
        ui.div(
            ui.tags.aside(
                ui.div(
                    ui.div(ui.span("01", class_="section-index"), ui.h2("Dados de entrada")),
                    ui.input_file(
                        "sample_files",
                        "Arquivo espacial",
                        multiple=True,
                        accept=VECTOR_ACCEPT,
                        button_label="Escolher arquivo",
                        placeholder="Nenhum arquivo selecionado",
                    ),
                    ui.p(
                        "GeoPackage e GeoJSON: um arquivo. Shapefile: selecione .shp, .dbf, "
                        ".shx e .prj juntos.",
                        class_="field-help",
                    ),
                    ui.input_selectize(
                        "sample_layer", "Camada de pontos", choices=[], options={"placeholder": "Carregue o arquivo"}
                    ),
                    ui.input_selectize(
                        "variable", "Variavel para interpolar", choices=[], options={"placeholder": "Selecione a camada"}
                    ),
                    ui.input_text(
                        "project_name",
                        "Municipio ou projeto",
                        placeholder="Ex.: Criciuma",
                        update_on="blur",
                    ),
                    class_="control-section",
                ),
                ui.div(
                    ui.div(ui.span("02", class_="section-index"), ui.h2("Grade e recorte")),
                    ui.input_numeric(
                        "resolution_m",
                        "Tamanho da celula (m)",
                        BASE_CONFIG.kriging.resolution_m,
                        min=1,
                        step=5,
                        update_on="blur",
                    ),
                    ui.p(
                        "O padrao validado e 50 m. Celulas menores acompanham melhor o contorno, "
                        "mas aumentam tempo e memoria.",
                        class_="field-help",
                    ),
                    ui.input_checkbox(
                        "use_ibge_mask",
                        "Recortar pela Malha Municipal (IBGE)",
                        value=False,
                    ),
                    ui.panel_conditional(
                        "input.use_ibge_mask",
                        ui.input_selectize(
                            "ibge_code_column",
                            "Coluna de Codigo IBGE",
                            choices={},
                            options={
                                "placeholder": "Selecione a coluna da entrada",
                            },
                        ),
                    ),
                    ui.panel_conditional(
                        "!input.use_ibge_mask",
                        ui.input_file(
                            "mask_files",
                            "Mascara externa (opcional)",
                            multiple=True,
                            accept=MASK_ACCEPT,
                            button_label="Escolher mascara",
                            placeholder="Usar apenas o buffer",
                        ),
                        ui.output_ui("mask_layer_control"),
                    ),
                    class_="control-section",
                ),
                _advanced_controls(),
                ui.output_ui("run_control"),
                ui.output_ui("execution_progress"),
                class_="control-panel reveal reveal-2",
            ),
            ui.tags.main(
                ui.output_ui("readiness"),
                ui.div(
                    ui.div(
                        ui.span("PRE-ANALISE", class_="card-kicker"),
                        ui.h2("Leitura da entrada"),
                        ui.p("Conferencia antes de qualquer calculo geoestatistico."),
                        class_="card-heading",
                    ),
                    ui.output_data_frame("preanalysis"),
                    class_="content-card",
                ),
                ui.div(
                    ui.div(
                        ui.span("ANDAMENTO", class_="card-kicker"),
                        ui.h2("Etapas da krigagem"),
                        ui.p("Cada etapa preserva tempo, memoria e mensagem de auditoria."),
                        class_="card-heading",
                    ),
                    ui.output_ui("stage_timeline"),
                    class_="content-card",
                ),
                class_="workspace-main reveal reveal-3",
            ),
            class_="workspace-grid",
        ),
        class_="page-shell configuration-shell",
    )


def _results_page() -> Any:
    return ui.div(
        ui.output_ui("results_header"),
        ui.output_ui("result_metrics"),
        ui.div(
            ui.div(
                ui.div(
                    ui.span("SUPERFICIE", class_="card-kicker"),
                    ui.h2("Previa do raster recortado"),
                    ui.p("Celulas NoData permanecem transparentes; o GeoTIFF preserva a grade completa."),
                    class_="card-heading",
                ),
                ui.output_ui("raster_preview"),
                class_="content-card preview-card",
            ),
            ui.div(
                ui.div(
                    ui.span("MODELO", class_="card-kicker"),
                    ui.h2("Comparacao dos ajustes teoricos"),
                    ui.p("Ranking Exp/Sph/Gau do mesmo motor usado na execucao automatica."),
                    class_="card-heading",
                ),
                ui.output_data_frame("model_comparison"),
                class_="content-card",
            ),
            class_="results-grid",
        ),
        ui.div(
            ui.div(
                ui.div(
                    ui.span("AUDITORIA", class_="card-kicker"),
                    ui.h2("Decisoes automaticas"),
                    class_="card-heading",
                ),
                ui.output_data_frame("decision_table"),
                class_="content-card",
            ),
            ui.div(
                ui.div(
                    ui.span("ENTREGA", class_="card-kicker"),
                    ui.h2("Pacote final"),
                    ui.p(
                        "GeoTIFFs, relatorio, tabelas tecnicas, ambiente e manifesto MD5 em um unico arquivo."
                    ),
                    class_="card-heading",
                ),
                ui.output_ui("download_actions"),
                class_="content-card delivery-card",
            ),
            class_="results-grid results-grid-bottom",
        ),
        class_="page-shell results-shell",
    )


def _queue_page() -> Any:
    return ui.div(
        ui.div(
            _eyebrow("PROCESSAMENTO EM LOTE"),
            ui.h1("Fila de Processamento"),
            ui.p("Execucoes locais organizadas na ordem de envio."),
            class_="page-intro queue-intro reveal reveal-1",
        ),
        ui.output_ui("queue_metrics"),
        ui.output_ui("queue_eta_panel"),
        ui.div(
            ui.div(
                ui.span("FILA", class_="card-kicker"),
                ui.h2("Municipios enviados"),
                class_="card-heading",
            ),
            ui.output_data_frame("queue_table"),
            class_="content-card queue-table-card reveal reveal-2",
        ),
        ui.div(
            ui.output_ui("queue_selection_summary"),
            ui.output_ui("queue_selected_actions"),
            class_="queue-action-row reveal reveal-3",
        ),
        class_="page-shell queue-shell",
    )


app_ui = ui.page_navbar(
    ui.head_content(
        ui.tags.meta(name="viewport", content="width=device-width, initial-scale=1"),
        ui.include_css(APP_ROOT / "www" / "styles.css", method="inline"),
    ),
    ui.nav_panel("Inicio", _landing_page(), value="home"),
    ui.nav_panel("Configurar", _configuration_page(), value="configure"),
    ui.nav_panel("Fila de Processamento", _queue_page(), value="queue"),
    ui.nav_panel("Resultados", _results_page(), value="results"),
    title=ui.div(
        ui.img(src="logo-lab-fsg-white.png", alt="Lab FSG", class_="brand-logo"),
        ui.span("Krigagem", class_="brand-name"),
        ui.span("PY", class_="brand-edition"),
        class_="app-brand",
    ),
    id="main_nav",
    selected="home",
    window_title="Krigagem PY",
    fillable=False,
    fluid=True,
    navbar_options=ui.navbar_options(position="static-top"),
)
