import re
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LAS to CSV Converter", layout="wide")

st.title("📄 LAS → CSV Converter")
st.caption("Konversi isi data file `.las` (depth + kurva log) langsung ke `.csv`, dengan opsi menyertakan kolom `WELL` dan format null value.")


def parse_las_to_dataframe(file_bytes: bytes, filename: str) -> tuple[pd.DataFrame, str, float]:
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
    df.insert(0, "WELL", well_name)
    return df, well_name, null_val


uploaded_files = st.file_uploader(
    "Upload file `.las`",
    type=["las"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload satu atau beberapa file `.las` untuk mulai mengonversi ke CSV.")
    st.stop()

col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
with col_opt1:
    include_well = st.checkbox("Sertakan kolom `WELL`", value=True)
with col_opt2:
    replace_null_nan = st.checkbox("Ubah nilai NULL LAS jadi kosong (NaN)", value=False)
with col_opt3:
    merge_files = st.checkbox("Gabungkan semua file jadi 1 CSV", value=True)
with col_opt4:
    delimiter = st.selectbox("Separator CSV", [",", ";", "\t"], format_func=lambda x: {";": "Semicolon (;)", "\t": "Tab"} .get(x, "Comma (,)"))

parsed_items = []
for f in uploaded_files:
    df, well_name, null_val = parse_las_to_dataframe(f.getvalue(), f.name)
    if df.empty:
        st.warning(f"Tidak ada data `~ASCII` terbaca pada `{f.name}`.")
        continue

    if replace_null_nan:
        num_cols = [c for c in df.columns if c != "WELL"]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[np.isclose(df[c], null_val, atol=1e-4), c] = np.nan

    if not include_well and "WELL" in df.columns:
        df = df.drop(columns=["WELL"])

    parsed_items.append((f.name, well_name, df))

if not parsed_items:
    st.stop()

# Filter kolom opsional
all_cols = list(dict.fromkeys(c for _, _, d in parsed_items for c in d.columns))
selected_cols = st.multiselect("Pilih kolom yang di-export", options=all_cols, default=all_cols)

if not selected_cols:
    st.warning("Pilih minimal 1 kolom.")
    st.stop()

prepared = [(fname, well, d.reindex(columns=selected_cols)) for fname, well, d in parsed_items]

if merge_files:
    merged_df = pd.concat([d for _, _, d in prepared], ignore_index=True)
    st.subheader(f"Preview CSV Gabungan ({len(merged_df):,} baris × {len(merged_df.columns)} kolom)")
    st.dataframe(merged_df.head(200), use_container_width=True, hide_index=True)

    csv_bytes = merged_df.to_csv(index=False, sep=delimiter).encode("utf-8")
    out_name = st.text_input("Nama file output", value="las_converted.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"

    st.download_button(
        "📥 Download CSV",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
    )
else:
    for fname, well, df in prepared:
        st.subheader(f"{fname} — Well: `{well}` ({len(df):,} baris)")
        st.dataframe(df.head(100), use_container_width=True, hide_index=True)
        csv_bytes = df.to_csv(index=False, sep=delimiter).encode("utf-8")
        base = fname.rsplit(".", 1)[0]
        st.download_button(
            f"📥 Download {base}.csv",
            data=csv_bytes,
            file_name=f"{base}.csv",
            mime="text/csv",
            key=f"dl_{fname}",
        )
