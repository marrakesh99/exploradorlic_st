from pathlib import Path
from st_aggrid import AgGrid, GridOptionsBuilder

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="Explorador de mercados: Licenciatura", layout="wide")


# =========================
# CONFIG
# =========================
DATA_NAME = "Base UIN Licenciatura 2014-2024 version corta.parquet"

COL_CICLO = "CICLO"
COL_CONTROL = "CONTROL"
COL_MODALIDAD = "NOMBRE MODALIDAD"
COL_ZM = "ZONA METROPOLITANA"
COL_AREA = "AREAS DE ESTUDIO"
COL_INSTITUCION = "NOMBRE INSTITUCION"
COL_ESCUELA = "NOMBRE ESCUELA"
COL_LAT = "LATITUD"
COL_LON = "LONGITUD"
COL_PI = "Primer Ingreso Total"


# =========================
# HELPERS
# =========================
def parse_numeric_series(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    s = s.replace(
        {
            "nan": np.nan,
            "None": np.nan,
            "": np.nan,
            "NULL": np.nan,
            "null": np.nan,
        }
    )

    s = s.str.replace(r"[^0-9,.\-]", "", regex=True)

    def parse_one(x):
        if pd.isna(x):
            return np.nan
        x = str(x).strip()
        if x == "":
            return np.nan

        if "," in x and "." not in x:
            x = x.replace(",", ".")
            try:
                return float(x)
            except ValueError:
                return np.nan

        if "," in x and "." in x:
            if x.rfind(",") > x.rfind("."):
                x = x.replace(".", "")
                x = x.replace(",", ".")
            else:
                x = x.replace(",", "")
            try:
                return float(x)
            except ValueError:
                return np.nan

        try:
            return float(x)
        except ValueError:
            return np.nan

    return s.apply(parse_one)


def parse_cycle(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.extract(r"(\d{4})")[0]
    return pd.to_numeric(s, errors="coerce").astype("Int64")


@st.cache_data
def load_data(file_source):
    df = pd.read_parquet(file_source)

    df.columns = df.columns.str.strip()

    required_cols = [
        COL_CICLO,
        COL_CONTROL,
        COL_MODALIDAD,
        COL_ZM,
        COL_AREA,
        COL_INSTITUCION,
        COL_ESCUELA,
        COL_LAT,
        COL_LON,
        COL_PI,
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")

    text_cols = [c for c in df.columns if df[c].dtype == "object"]
    for c in text_cols:
        df[c] = df[c].astype(str).str.strip()
        df[c] = df[c].replace({"nan": np.nan, "None": np.nan, "": np.nan})

    for col in [COL_LAT, COL_LON, COL_PI]:
        df[col] = parse_numeric_series(df[col])

    df.loc[~df[COL_LAT].between(-90, 90), COL_LAT] = np.nan
    df.loc[~df[COL_LON].between(-180, 180), COL_LON] = np.nan

    df["CICLO_NUM"] = parse_cycle(df[COL_CICLO])

    return df


def format_int(n):
    if pd.isna(n):
        return "-"
    return f"{int(round(n)):,}"


def format_kpi_mil(n):
    if pd.isna(n):
        return "-"
    if abs(n) >= 1000:
        return f"{n/1000:.0f} mil"
    return f"{int(round(n))}"


def format_pct(x):
    if pd.isna(x):
        return "-"
    return f"{x*100:.1f} %"


def calc_cagr(start_value, end_value, periods):
    if pd.isna(start_value) or pd.isna(end_value):
        return np.nan
    if start_value <= 0 or periods <= 0:
        return np.nan
    return (end_value / start_value) ** (1 / periods) - 1


def apply_filters(
    df: pd.DataFrame,
    control_sel,
    modalidad_sel,
    zm_sel,
    area_sel,
):
    out = df.copy()

    if control_sel != "Todos":
        out = out[out[COL_CONTROL] == control_sel]

    if modalidad_sel != "Todas":
        out = out[out[COL_MODALIDAD] == modalidad_sel]

    if zm_sel != "Todas":
        out = out[out[COL_ZM] == zm_sel]

    if area_sel != "Todas":
        out = out[out[COL_AREA] == area_sel]

    return out


def build_map_df(
    filtered_2024: pd.DataFrame,
    selected_institution: str | None = None,
):
    group_cols = [COL_ESCUELA, COL_INSTITUCION, COL_LAT, COL_LON]

    map_df = (
        filtered_2024.dropna(subset=[COL_LAT, COL_LON])
        .groupby(group_cols, as_index=False)[COL_PI]
        .sum()
    )

    if map_df.empty:
        return map_df

    values = map_df[COL_PI].fillna(0).clip(lower=0)

    q10 = values.quantile(0.10)
    q90 = values.quantile(0.90)

    if pd.isna(q10) or pd.isna(q90) or q90 <= q10:
        map_df["radius"] = 600
    else:
        scaled = (values.clip(lower=q10, upper=q90) - q10) / (q90 - q10)
        map_df["radius"] = 250 + scaled * 1400

    map_df["is_institution_selected"] = False
    if selected_institution:
        map_df["is_institution_selected"] = map_df[COL_INSTITUCION].eq(selected_institution)

    map_df["fill_color"] = map_df["is_institution_selected"].apply(
        lambda x: [220, 38, 38, 210] if x else [37, 99, 235, 140]
    )

    map_df["label_institucion"] = np.where(
        map_df[COL_INSTITUCION] == map_df[COL_ESCUELA],
        map_df[COL_INSTITUCION],
        map_df[COL_INSTITUCION] + "<br/><span style='color:#555'>" + map_df[COL_ESCUELA] + "</span>"
    )

    return map_df


def get_view_state(map_df: pd.DataFrame):
    if map_df.empty:
        return pdk.ViewState(
            latitude=21.8853,
            longitude=-102.2916,
            zoom=9,
            pitch=0,
        )

    coords = map_df[[COL_LAT, COL_LON]].dropna().copy()

    if coords.empty:
        return pdk.ViewState(
            latitude=21.8853,
            longitude=-102.2916,
            zoom=9,
            pitch=0,
        )

    center_lat = coords[COL_LAT].median()
    center_lon = coords[COL_LON].median()

    coords["dist"] = np.sqrt(
        (coords[COL_LAT] - center_lat) ** 2 +
        (coords[COL_LON] - center_lon) ** 2
    )

    q1 = coords["dist"].quantile(0.25)
    q3 = coords["dist"].quantile(0.75)
    iqr = q3 - q1
    threshold = q3 + 2.5 * iqr

    core = coords[coords["dist"] <= threshold].copy()

    if len(core) < max(3, int(len(coords) * 0.5)):
        core = coords.copy()

    lat_min = core[COL_LAT].min()
    lat_max = core[COL_LAT].max()
    lon_min = core[COL_LON].min()
    lon_max = core[COL_LON].max()

    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2

    lat_span = max(lat_max - lat_min, 0.01)
    lon_span = max(lon_max - lon_min, 0.01)

    lat_span *= 1.35
    lon_span *= 1.35

    span = max(lat_span, lon_span)

    if span > 12:
        zoom = 5
    elif span > 8:
        zoom = 6
    elif span > 4:
        zoom = 7
    elif span > 2:
        zoom = 8
    elif span > 1:
        zoom = 9
    elif span > 0.5:
        zoom = 10
    elif span > 0.25:
        zoom = 11
    else:
        zoom = 12

    zoom = min(zoom, 9)

    return pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=0,
    )


def build_table_by_institution(filtered: pd.DataFrame):
    years = [2020, 2021, 2022, 2023, 2024]

    tmp = filtered[filtered["CICLO_NUM"].isin(years)].copy()

    table = (
        tmp.pivot_table(
            index=COL_INSTITUCION,
            columns="CICLO_NUM",
            values=COL_PI,
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )

    for y in years:
        if y not in table.columns:
            table[y] = 0

    rename_map = {y: f"PI {y}" for y in years}
    table = table.rename(columns=rename_map)

    ordered_cols = [COL_INSTITUCION] + [f"PI {y}" for y in years]
    table = table[ordered_cols].sort_values("PI 2024", ascending=False)

    return table


def build_table_by_area(filtered: pd.DataFrame):
    years = [2020, 2021, 2022, 2023, 2024]

    tmp = filtered[filtered["CICLO_NUM"].isin(years)].copy()

    table = (
        tmp.pivot_table(
            index=COL_AREA,
            columns="CICLO_NUM",
            values=COL_PI,
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )

    for y in years:
        if y not in table.columns:
            table[y] = 0

    rename_map = {y: f"PI {y}" for y in years}
    table = table.rename(columns=rename_map)

    ordered_cols = [COL_AREA] + [f"PI {y}" for y in years]
    table = table[ordered_cols].sort_values("PI 2024", ascending=False)

    return table


# =========================
# STYLES
# =========================
st.markdown(
    """
    <style>
        .main .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1.5rem;
            max-width: 1400px;
        }
        .ag-row-hover {
            background-color: rgba(59, 130, 246, 0.08) !important;
        }
        .kpi-card {
            background: white;
            border: 1px solid #dbe7f3;
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 4px 10px rgba(16, 24, 40, 0.08);
            min-height: 110px;
        }
        .kpi-value {
            font-size: 2.1rem;
            font-weight: 700;
            color: #1f2937;
            margin-bottom: 0.25rem;
        }
        .kpi-label {
            font-size: 1rem;
            color: #6b7280;
        }
        .filter-wrap {
            background: #8fc0ef;
            padding: 14px 16px 6px 16px;
            border-radius: 18px;
            box-shadow: 0 4px 10px rgba(16, 24, 40, 0.10);
            margin-bottom: 18px;
        }
        .section-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #111827;
            margin: 0 0 8px 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================
# TITLE
# =========================
st.title("Explorador de mercados: Licenciatura", anchor=False)


# =========================
# LOAD DATA
# =========================
local_path = Path(DATA_NAME)

if not local_path.exists():
    st.error(f"No encontré el archivo '{DATA_NAME}' en la carpeta.")
    st.stop()

df = load_data(local_path)


# =========================
# FILTERS
# =========================
controls = ["Todos"] + sorted(df[COL_CONTROL].dropna().unique().tolist())
modalidades = ["Todas"] + sorted(df[COL_MODALIDAD].dropna().unique().tolist())
zms = ["Todas"] + sorted(df[COL_ZM].dropna().unique().tolist())
areas = ["Todas"] + sorted(df[COL_AREA].dropna().unique().tolist())

st.markdown('<div class="filter-wrap">', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)

with c1:
    control_sel = st.selectbox(
        "CONTROL",
        controls,
        index=controls.index("PRIVADO") if "PRIVADO" in controls else 0,
    )

with c2:
    modalidad_sel = st.selectbox("MODALIDAD", modalidades, index=0)

with c3:
    zm_sel = st.selectbox(
        "ZONA METROPOLITANA",
        zms,
        index=zms.index("ZM DE AGUASCALIENTES") if "ZM DE AGUASCALIENTES" in zms else 0,
    )

with c4:
    area_sel = st.selectbox("AREAS DE ESTUDIO", areas, index=0)

st.markdown("</div>", unsafe_allow_html=True)

filtered = apply_filters(df, control_sel, modalidad_sel, zm_sel, area_sel)

if filtered.empty:
    st.warning("No hay datos con esa combinación de filtros.")
    st.stop()


# =========================
# KPI CALCULATIONS
# =========================
pi_2024 = filtered.loc[filtered["CICLO_NUM"] == 2024, COL_PI].sum(min_count=1)

planteles = (
    filtered[[COL_ESCUELA, COL_LAT, COL_LON]]
    .drop_duplicates()
    .shape[0]
)

pi_2014 = filtered.loc[filtered["CICLO_NUM"] == 2014, COL_PI].sum(min_count=1)
cagr = calc_cagr(pi_2014, pi_2024, 10)

k1, k2, k3 = st.columns(3)

with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-value">{format_kpi_mil(pi_2024)}</div>
            <div class="kpi-label">Primer Ingreso 2024</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-value">{format_int(planteles)}</div>
            <div class="kpi-label">Número de Planteles</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-value">{format_pct(cagr)}</div>
            <div class="kpi-label">CAGR Primer Ingreso 2014-2024</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# LOWER SECTION
# =========================
left, right = st.columns([1.05, 1.8], gap="large")

# Primero construimos la tabla para capturar la selección
selected_institution = None
view = None

with right:
    st.markdown('<div class="section-title">Detalle</div>', unsafe_allow_html=True)

    view = st.radio(
        "Vista",
        options=["Institución", "Área de Estudio"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Institución":
        table = build_table_by_institution(filtered).copy()

        gb = GridOptionsBuilder.from_dataframe(table)

        gb.configure_default_column(
            sortable=True,
            resizable=True,
            filter=False,
        )

        gb.configure_column(
            COL_INSTITUCION,
            header_name="INSTITUCIÓN",
            minWidth=280,
            wrapText=True,
            autoHeight=True,
        )

        for col in ["PI 2020", "PI 2021", "PI 2022", "PI 2023", "PI 2024"]:
            gb.configure_column(
                col,
                type=["numericColumn"],
                valueFormatter="x.toLocaleString()",
            )

        gb.configure_selection(
            selection_mode="single",
            use_checkbox=False,
        )

        grid_options = gb.build()
        grid_options["rowHeight"] = 34
        grid_options["domLayout"] = "normal"

        grid_response = AgGrid(
            table,
            gridOptions=grid_options,
            theme="streamlit",
            height=500,
            fit_columns_on_grid_load=True,
            allow_unsafe_jscode=True,
            update_on=["selectionChanged"],
        )

        selected_rows = grid_response.get("selected_rows", [])

        selected_institution = None
        if isinstance(selected_rows, list) and len(selected_rows) > 0:
            selected_institution = selected_rows[0][COL_INSTITUCION]
        elif hasattr(selected_rows, "empty") and not selected_rows.empty:
            selected_institution = selected_rows.iloc[0][COL_INSTITUCION]

    else:
        selected_institution = None
        table = build_table_by_area(filtered)
        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True,
            column_config={
                COL_AREA: st.column_config.TextColumn("ÁREA DE ESTUDIO"),
                "PI 2020": st.column_config.NumberColumn("PI 2020", format="%,d"),
                "PI 2021": st.column_config.NumberColumn("PI 2021", format="%,d"),
                "PI 2022": st.column_config.NumberColumn("PI 2022", format="%,d"),
                "PI 2023": st.column_config.NumberColumn("PI 2023", format="%,d"),
                "PI 2024": st.column_config.NumberColumn("PI 2024", format="%,d"),
            },
            height=500,
        )

with left:
    st.markdown('<div class="section-title">Planteles</div>', unsafe_allow_html=True)

    escuelas_base = filtered[filtered["CICLO_NUM"] == 2024].copy()

    map_df = build_map_df(
        escuelas_base,
        selected_institution=selected_institution if view == "Institución" else None,
    )

    if selected_institution:
        st.caption(f"Institución seleccionada: {selected_institution}")

    if map_df.empty:
        st.warning("No hay coordenadas válidas para mostrar en el mapa con los filtros seleccionados.")
    else:
        layer = pdk.Layer(
            "ScatterplotLayer",
            data=map_df,
            get_position=f"[{COL_LON}, {COL_LAT}]",
            get_fill_color="fill_color",
            get_radius="radius",
            pickable=True,
            stroked=True,
            filled=True,
            opacity=0.45,
            radius_min_pixels=2,
            radius_max_pixels=40,
            line_width_min_pixels=1,
            get_line_color=[255, 255, 255, 180],
        )

        tooltip = {
            "html": """
                <div style="
                    font-size:11px;
                    line-height:1.2;
                    max-width:180px;
                    white-space:normal;
                    word-wrap:break-word;
                    overflow-wrap:break-word;
                ">
                    <b>{label_institucion}</b><br/>
                    PI: {Primer Ingreso Total}
                </div>
            """,
            "style": {
                "backgroundColor": "white",
                "color": "black",
                "padding": "6px 8px",
                "borderRadius": "6px",
                "boxShadow": "0px 2px 6px rgba(0,0,0,0.15)",
            },
        }

        st.pydeck_chart(
            pdk.Deck(
                map_provider="carto",
                map_style="light",
                initial_view_state=get_view_state(map_df),
                layers=[layer],
                tooltip=tooltip,
            ),
            use_container_width=True,
        )