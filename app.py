import re
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LAS to Well Tops CSV", layout="wide")

st.title("🛢️ LAS → CSV (`WELL`, `TOPS`, `MD`)")
st.caption("Upload file `.las` dan langsung export CSV berformat `WELL, TOPS, MD` (dengan 2 angka desimal).")

# Nama template zona sesuai contoh (Z-A_TOP s/d Z-E_BASE)
DEFAULT_TOP_NAMES = [
    "Z-A_TOP", "Z-A_BASE", "Z-B_SAND",
    "Z-C_TOP", "Z-C_PAY", "Z-D_TOP",
    "Z-E_TOP", "Z-E_PAY", "Z-E_BASE",
]


def parse_las(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str, float]:
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    section = None
    well_name = filename.rsplit(".", 1)[0]
    null_val = -999.25
    curves = []
    rows = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("~"):
            sec = line[1:].strip().upper()
            if sec.startswith("V"):
                section = "V"
            elif sec.startswith("W"):
                section = "W"
            elif sec.startswith("C"):
                section = "C"
            elif sec.startswith("A"):
                section = "A"
            else:
                section = "OTHER"
            continue

        if section in ("V", "W"):
            m = re.match(r"^([A-Za-z0-9_]+)\s*\.\s*([^:]*)(?::(.*))?$", line)
            if m:
                code = m.group(1).strip().upper()
                val = m.group(2).strip()
                if code == "WELL" and val:
                    well_name = val
                elif code == "NULL":
                    try:
                        null_val = float(val)
                    except ValueError:
                        pass

        elif section == "C":
            m = re.match(r"^([A-Za-z0-9_]+)\s*\.", line)
            if m:
                curves.append(m.group(1).strip().upper())

        elif section == "A":
            parts = line.split()
            if len(parts) >= 2:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue

    if not rows:
        return pd.DataFrame(), well_name, null_val

    max_cols = max(len(r) for r in rows)
    padded = [r + [np.nan] * (max_cols - len(r)) for r in rows]
    cols = curves[:max_cols] if len(curves) >= max_cols else (
        curves + [f"CURVE_{i}" for i in range(len(curves), max_cols)]
    )

    df = pd.DataFrame(padded, columns=cols)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[np.isclose(df[c], null_val, atol=1e-4), c] = np.nan

    return df, well_name, null_val


def pick_gr_column(df: pd.DataFrame) -> str | None:
    priority = ["GRSG", "GR", "SGR", "CGR", "GAMMA"]
    for p in priority:
        for col in df.columns[1:]:
            if col.upper() == p:
                return col
    for col in df.columns[1:]:
        if "GR" in col.upper():
            return col
    return df.columns[1] if len(df.columns) > 1 else None


def las_to_well_tops(df: pd.DataFrame, well_name: str, method: str, gr_cutoff: float, min_thick: float) -> pd.DataFrame:
    if df.empty or len(df.columns) < 1:
        return pd.DataFrame(columns=["WELL", "TOPS", "MD"])

    depth_col = df.columns[0]
    valid = df.dropna(subset=[depth_col]).sort_values(by=depth_col)
    if valid.empty:
        return pd.DataFrame(columns=["WELL", "TOPS", "MD"])

    min_md = float(valid[depth_col].min())
    max_md = float(valid[depth_col].max())

    records = []

    if method == "Otomatis dari GR / Kurva (Sand-Shale Cutoff)":
        curve_col = pick_gr_column(valid)
        if curve_col is None or valid[curve_col].dropna().empty:
            return pd.DataFrame(columns=["WELL", "TOPS", "MD"])

        sub = valid[[depth_col, curve_col]].dropna().copy()
        sub["STATE"] = np.where(sub[curve_col] <= gr_cutoff, "SAND", "SHALE")
        sub["CHANGE"] = sub["STATE"] != sub["STATE"].shift(1)
        transitions = sub[sub["CHANGE"]].reset_index(drop=True)

        zone_idx = 1
        last_md = None
        for _, row in transitions.iterrows():
            md_val = float(row[depth_col])
            if last_md is not None and (md_val - last_md) < min_thick:
                continue
            label = f"Z-{zone_idx}_{row['STATE']}"
            records.append({"WELL": well_name, "TOPS": label, "MD": round(md_val, 2)})
            last_md = md_val
            zone_idx += 1

    else:
        # Template 9 marker proporsional (Z-A_TOP s/d Z-E_BASE)
        fracs = np.linspace(0.0, 0.90, len(DEFAULT_TOP_NAMES))
        for name, frac in zip(DEFAULT_TOP_NAMES, fracs):
            md_val = min_md + frac * (max_md - min_md)
            records.append({"WELL": well_name, "TOPS": name, "MD": round(md_val, 2)})

    return pd.DataFrame(records, columns=["WELL", "TOPS", "MD"])


# UI
uploaded_files = st.file_uploader(
    "Upload file `.las` (bisa banyak well sekaligus)",
    type=["las"],
    accept_multiple_files=True,
)

c1, c2, c3 = st.columns([1.8, 1, 1])
with c1:
    method = st.selectbox(
        "Cara otomatis isi kolom `TOPS` & `MD`",
        [
            "Template 9 Marker (Z-A_TOP s/d Z-E_BASE)",
            "Otomatis dari GR / Kurva (Sand-Shale Cutoff)",
        ],
    )
with c2:
    gr_cutoff = st.number_input("Cutoff GR (API)", value=65.0, step=5.0, disabled="GR" not in method)
with c3:
    min_thick = st.number_input("Tebal min. zona (m)", value=10.0, step=1.0, disabled="GR" not in method)

if not uploaded_files:
    st.info("Upload file `.las` untuk langsung membuat tabel `WELL`, `TOPS`, `MD` dan file CSV-nya.")
    st.stop()

all_tops = []
for f in uploaded_files:
    df_las, well_name, _ = parse_las(f.getvalue(), f.name)
    tops_df = las_to_well_tops(df_las, well_name, method, gr_cutoff, min_thick)
    if not tops_df.empty:
        all_tops.append(tops_df)
    else:
        st.warning(f"Data depth valid tidak ditemukan di `{f.name}`.")

if not all_tops:
    st.stop()

result_df = pd.concat(all_tops, ignore_index=True)

st.subheader("Hasil (`WELL`, `TOPS`, `MD`) — Bisa Langsung Diedit")
edited_df = st.data_editor(
    result_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
    },
)

export_df = edited_df.dropna(subset=["WELL", "TOPS", "MD"]).copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = export_df["MD"].astype(float).map(lambda x: f"{x:.2f}")

csv_bytes = export_df.to_csv(index=False).encode("utf-8")

st.divider()
dl1, dl2 = st.columns([2, 1])
with dl1:
    out_name = st.text_input("Nama File CSV", value="well_tops.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"
with dl2:
    st.write("")
    st.write("")
    st.download_button(
        "📥 Download CSV",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

with st.expander("Preview Raw CSV"):
    st.code(csv_bytes.decode("utf-8"), language="csv")
