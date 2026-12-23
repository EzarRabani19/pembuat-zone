import re
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LAS → Well Tops CSV (ESCA Ready)", layout="wide")
st.title("🛢️ LAS → Well Tops CSV (`WELL`, `TOPS`, `MD`)")
st.caption(
    "Standalone app untuk membaca file `.las`, mencocokkan referensi tops, "
    "membuat draft zona berurutan, lalu export CSV standar & ESCA-ready."
)

DEFAULT_TOP_NAMES = [
    "Z-A_TOP", "Z-A_BASE", "Z-B_SAND",
    "Z-C_TOP", "Z-C_PAY", "Z-D_TOP",
    "Z-E_TOP", "Z-E_PAY", "Z-E_BASE",
]

CURVE_KEYWORDS = (
    "GR", "GRSG", "SGR", "CGR",
    "RHOB", "NPHI",
    "DT", "DTC", "DTS",
    "RT", "ILD", "RES",
)


def norm_well(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def parse_las(file_bytes: bytes, filename: str) -> dict:
    text = file_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()

    section = None
    well_name = filename.rsplit(".", 1)[0]
    null_val = -999.25
    curves = []
    rows = []
    embedded_tops = []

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
            elif sec.startswith("P") or sec.startswith("O"):
                section = "META"
            else:
                section = "OTHER"
            continue

        if section in ("V", "W"):
            m = re.match(r"^([A-Za-z0-9_]+)\s*\.\s*([^:]*)(?::(.*))?$", line)
            if m:
                code, val = m.group(1).strip().upper(), m.group(2).strip()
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
        elif section == "META":
            m = re.match(r"^([A-Za-z0-9_\-]+)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", line)
            if m:
                embedded_tops.append((m.group(1).strip(), float(m.group(2))))

    if not rows:
        return {
            "file": filename,
            "well": well_name,
            "df": pd.DataFrame(),
            "embedded_tops": embedded_tops,
            "null": null_val,
        }

    max_cols = max(len(r) for r in rows)
    padded = [r + [np.nan] * (max_cols - len(r)) for r in rows]
    cols = (
        curves[:max_cols]
        if len(curves) >= max_cols
        else curves + [f"CURVE_{i}" for i in range(len(curves), max_cols)]
    )

    df = pd.DataFrame(padded, columns=cols)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df.loc[np.isclose(df[col], null_val, atol=1e-4), col] = np.nan
        df.loc[(df[col] <= -900.0) | (df[col] >= 9000.0), col] = np.nan

    depth_col = df.columns[0]
    df = df.dropna(subset=[depth_col]).copy()
    df = df[(df[depth_col] > 0.0) & (df[depth_col] < 20000.0)].sort_values(by=depth_col)

    return {
        "file": filename,
        "well": well_name,
        "df": df.reset_index(drop=True),
        "embedded_tops": embedded_tops,
        "null": null_val,
    }


def snap_md_to_gradient(df: pd.DataFrame, target_md: float, tol: float) -> float:
    if df.empty or tol <= 0:
        return target_md

    depth_col = df.columns[0]
    depths = df[depth_col].to_numpy(dtype=float)
    mask = np.abs(depths - target_md) <= tol
    if mask.sum() < 3:
        return target_md

    scores = np.zeros_like(depths)
    used = 0
    for col in df.columns[1:]:
        if not any(k in col.upper() for k in CURVE_KEYWORDS):
            continue
        vals = df[col].interpolate(limit_direction="both").to_numpy(dtype=float)
        if np.all(np.isnan(vals)):
            continue
        smooth = pd.Series(vals).rolling(5, min_periods=1, center=True).median().to_numpy()
        grad = np.abs(np.gradient(smooth, depths, edge_order=1))
        p95 = np.nanpercentile(grad, 95)
        if np.isfinite(p95) and p95 > 0:
            scores += np.nan_to_num(grad / p95, nan=0.0)
            used += 1

    if used == 0:
        return target_md

    cand_idx = np.where(mask)[0]
    return float(depths[cand_idx[int(np.argmax(scores[cand_idx]))]])


def auto_draft_segments(df: pd.DataFrame, n_segments: int = 8) -> list[tuple[str, float, str]]:
    if df.empty:
        return []
    depth_col = df.columns[0]
    depths = df[depth_col].to_numpy(dtype=float)
    if len(depths) < 10:
        return []

    score = np.zeros_like(depths)
    used = 0
    for col in df.columns[1:]:
        if not any(k in col.upper() for k in CURVE_KEYWORDS):
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        v = v.mask((v <= -900.0) | (v >= 9000.0))
        if v.dropna().empty:
            continue
        v_interp = v.interpolate(limit_direction="both").to_numpy(dtype=float)
        sm = pd.Series(v_interp).rolling(11, min_periods=1, center=True).median().to_numpy()
        g = np.abs(np.gradient(sm, depths, edge_order=1))
        p95 = np.nanpercentile(g, 95)
        if np.isfinite(p95) and p95 > 0:
            score += np.nan_to_num(g / p95, nan=0.0)
            used += 1

    edges = np.linspace(depths.min(), depths.max(), n_segments + 1)
    results = []
    for i in range(n_segments):
        mask = (depths >= edges[i]) & (depths <= edges[i + 1])
        if not np.any(mask):
            continue
        seg_idx = np.where(mask)[0]
        if used > 0:
            best_i = seg_idx[int(np.argmax(score[seg_idx]))]
            md_val = float(depths[best_i])
            src = "AUTO_DRAFT"
        else:
            md_val = float(depths[seg_idx[0]])
            src = "DEPTH_SEG"
        results.append((f"AUTO_TOP_{i + 1:02d}", md_val, src))
    return results


las_files = st.file_uploader(
    "1. Upload file `.las` (bisa multi-well)",
    type=["las"],
    accept_multiple_files=True,
)
ref_file = st.file_uploader(
    "2. (Opsional) Upload referensi tops CSV/XLSX (`WELL`, `TOPS`, `MD`)",
    type=["csv", "xlsx"],
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    strict_range = st.checkbox("Filter MD di luar rentang LAS", value=True)
with c2:
    enable_snap = st.checkbox("Snap MD ke gradien kurva", value=False)
with c3:
    snap_tol = st.number_input(
        "Radius snap (±m)",
        min_value=0.5,
        max_value=50.0,
        value=3.0,
        step=0.5,
        disabled=not enable_snap,
    )
with c4:
    n_segments = st.number_input("Jumlah zona draft", min_value=2, max_value=30, value=8, step=1)

if not las_files:
    st.info("Upload minimal satu file `.las` untuk mulai.")
    st.stop()

parsed = [parse_las(f.getvalue(), f.name) for f in las_files]

diag_rows = []
for p in parsed:
    df = p["df"]
    dcol = df.columns[0] if not df.empty else None
    diag_rows.append({
        "FILE": p["file"],
        "WELL_LAS": p["well"],
        "MIN_MD": round(float(df[dcol].min()), 2) if dcol and not df.empty else None,
        "MAX_MD": round(float(df[dcol].max()), 2) if dcol and not df.empty else None,
        "ROWS": len(df),
        "EMBEDDED_TOPS": len(p["embedded_tops"]),
        "CURVES": ", ".join(df.columns[1:7]) if not df.empty else "",
    })

with st.expander("Diagnostik header & rentang MD tiap LAS", expanded=True):
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)

fallback_mode = st.selectbox(
    "Mode jika tidak ada referensi / tidak cocok",
    [
        "Auto-draft segmen berurutan (multi-kurva)",
        "Template 9 marker proporsional",
        "Kosongkan (wajib referensi)",
    ],
)

ref_norm = None
if ref_file is not None:
    ref_df = (
        pd.read_csv(ref_file)
        if ref_file.name.lower().endswith(".csv")
        else pd.read_excel(ref_file)
    )
    ref_df.columns = [str(c).strip().upper() for c in ref_df.columns]
    if {"WELL", "TOPS", "MD"}.issubset(ref_df.columns):
        ref_norm = ref_df.copy()
        ref_norm["_WKEY"] = ref_norm["WELL"].astype(str).map(norm_well)
    else:
        st.warning("File referensi harus memiliki kolom `WELL`, `TOPS`, dan `MD`.")

rows_out = []
for p in parsed:
    well = p["well"]
    df = p["df"]
    dcol = df.columns[0] if not df.empty else None
    min_md = float(df[dcol].min()) if dcol and not df.empty else None
    max_md = float(df[dcol].max()) if dcol and not df.empty else None

    candidates = []
    if ref_norm is not None:
        sub_ref = ref_norm[ref_norm["_WKEY"] == norm_well(well)]
        for _, r in sub_ref.iterrows():
            try:
                candidates.append((str(r["TOPS"]).strip(), float(r["MD"]), "REF_TABLE"))
            except (ValueError, TypeError):
                continue
    elif p["embedded_tops"]:
        for name, md in p["embedded_tops"]:
            candidates.append((name, float(md), "LAS_META"))
    elif min_md is not None and max_md is not None and max_md > min_md:
        if fallback_mode == "Template 9 marker proporsional":
            for name, frac in zip(DEFAULT_TOP_NAMES, np.linspace(0.0, 0.9, len(DEFAULT_TOP_NAMES))):
                candidates.append((name, min_md + frac * (max_md - min_md), "TEMPLATE_DRAFT"))
        elif fallback_mode == "Auto-draft segmen berurutan (multi-kurva)":
            candidates.extend(auto_draft_segments(df, int(n_segments)))

    for top_name, md_val, src in candidates:
        if strict_range and min_md is not None and max_md is not None and not (min_md <= md_val <= max_md):
            continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({
            "WELL": well,
            "TOPS": top_name,
            "MD": round(float(final_md), 2),
            "SOURCE": src,
        })

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada baris `WELL, TOPS, MD` yang dihasilkan. Cek tabel diagnostik atau ubah mode fallback.")
    st.stop()

st.subheader("Review & Edit (`WELL`, `TOPS`, `MD`)")
edited = st.data_editor(
    out_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
        "SOURCE": st.column_config.TextColumn("SOURCE"),
    },
)

export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = pd.to_numeric(export_df["MD"], errors="coerce").round(2)
export_df = export_df.dropna(subset=["MD"])

csv_text = export_df.to_csv(index=False, lineterminator="\n")
csv_bytes = csv_text.encode("utf-8")

st.divider()
dl1, dl2 = st.columns([2, 1])
with dl1:
    out_name = st.text_input("Nama File CSV Standar", value="well_tops.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"
with dl2:
    st.write("")
    st.write("")
    st.download_button(
        "📥 Download CSV Standar",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.subheader("Export Khusus ESCA")
esca_well_map_raw = st.text_area(
    "Override nama WELL (opsional, format: NAMA_LAS=NAMA_ESCA per baris)",
    placeholder="LS Land L.L.C. No. 1-7=WELL_01",
    height=70,
)
well_overrides = {}
for line in esca_well_map_raw.splitlines():
    if "=" in line:
        src_w, dst_w = line.split("=", 1)
        well_overrides[src_w.strip()] = dst_w.strip()

esca_df = export_df.copy()
if well_overrides:
    esca_df["WELL"] = esca_df["WELL"].replace(well_overrides)

esca_df = (
    esca_df.drop_duplicates(subset=["WELL", "TOPS", "MD"])
    .sort_values(by=["WELL", "MD"], ascending=[True, True])
    .reset_index(drop=True)
)

esca_csv_text = esca_df.to_csv(index=False, lineterminator="\n")
st.download_button(
    "📥 Download CSV (ESCA Ready)",
    data=esca_csv_text.encode("utf-8"),
    file_name="well_tops_esca.csv",
    mime="text/csv",
    use_container_width=True,
)

with st.expander("Preview Raw CSV (ESCA Ready)"):
    st.code(esca_csv_text, language="csv")
 in candidates:
        if strict_range and min_md is not None and max_md is not None and not (min_md <= md_val <= max_md):
            continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({
            "WELL": well,
            "TOPS": top_name,
            "MD": round(float(final_md), 2),
            "SOURCE": src,
        })

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada baris `WELL, TOPS, MD` yang dihasilkan. Cek tabel diagnostik atau ubah mode fallback.")
    st.stop()

st.subheader("Review & Edit (`WELL`, `TOPS`, `MD`)")
edited = st.data_editor(
    out_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
        "SOURCE": st.column_config.TextColumn("SOURCE"),
    },
)

export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = pd.to_numeric(export_df["MD"], errors="coerce").round(2)
export_df = export_df.dropna(subset=["MD"])

csv_text = export_df.to_csv(index=False, lineterminator="\n")
csv_bytes = csv_text.encode("utf-8")

st.divider()
dl1, dl2 = st.columns([2, 1])
with dl1:
    out_name = st.text_input("Nama File CSV Standar", value="well_tops.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"
with dl2:
    st.write("")
    st.write("")
    st.download_button(
        "📥 Download CSV Standar",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.subheader("Export Khusus ESCA")
esca_well_map_raw = st.text_area(
    "Override nama WELL (opsional, format: NAMA_LAS=NAMA_ESCA per baris)",
    placeholder="LS Land L.L.C. No. 1-7=WELL_01",
    height=70,
)
well_overrides = {}
for line in esca_well_map_raw.splitlines():
    if "=" in line:
        src_w, dst_w = line.split("=", 1)
        well_overrides[src_w.strip()] = dst_w.strip()

esca_df = export_df.copy()
if well_overrides:
    esca_df["WELL"] = esca_df["WELL"].replace(well_overrides)

esca_df = (
    esca_df.drop_duplicates(subset=["WELL", "TOPS", "MD"])
    .sort_values(by=["WELL", "MD"], ascending=[True, True])
    .reset_index(drop=True)
)

esca_csv_text = esca_df.to_csv(index=False, lineterminator="\n")
st.download_button(
    "📥 Download CSV (ESCA Ready)",
    data=esca_csv_text.encode("utf-8"),
    file_name="well_tops_esca.csv",
    mime="text/csv",
    use_container_width=True,
)

with st.expander("Preview Raw CSV (ESCA Ready)"):
    st.code(esca_csv_text, language="csv")
 in candidates:
        if strict_range and min_md is not None and max_md is not None and not (min_md <= md_val <= max_md):
            continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({
            "WELL": well,
            "TOPS": top_name,
            "MD": round(float(final_md), 2),
            "SOURCE": src,
        })

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada baris `WELL, TOPS, MD` yang dihasilkan. Cek tabel diagnostik atau ubah mode fallback.")
    st.stop()

st.subheader("Review & Edit (`WELL`, `TOPS`, `MD`)")
edited = st.data_editor(
    out_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
        "SOURCE": st.column_config.TextColumn("SOURCE"),
    },
)

export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = pd.to_numeric(export_df["MD"], errors="coerce").round(2)
export_df = export_df.dropna(subset=["MD"])

csv_text = export_df.to_csv(index=False, lineterminator="\n")
csv_bytes = csv_text.encode("utf-8")

st.divider()
dl1, dl2 = st.columns([2, 1])
with dl1:
    out_name = st.text_input("Nama File CSV Standar", value="well_tops.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"
with dl2:
    st.write("")
    st.write("")
    st.download_button(
        "📥 Download CSV Standar",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.subheader("Export Khusus ESCA")
esca_well_map_raw = st.text_area(
    "Override nama WELL (opsional, format: NAMA_LAS=NAMA_ESCA per baris)",
    placeholder="LS Land L.L.C. No. 1-7=WELL_01",
    height=70,
)
well_overrides = {}
for line in esca_well_map_raw.splitlines():
    if "=" in line:
        src_w, dst_w = line.split("=", 1)
        well_overrides[src_w.strip()] = dst_w.strip()

esca_df = export_df.copy()
if well_overrides:
    esca_df["WELL"] = esca_df["WELL"].replace(well_overrides)

esca_df = (
    esca_df.drop_duplicates(subset=["WELL", "TOPS", "MD"])
    .sort_values(by=["WELL", "MD"], ascending=[True, True])
    .reset_index(drop=True)
)

esca_csv_text = esca_df.to_csv(index=False, lineterminator="\n")
st.download_button(
    "📥 Download CSV (ESCA Ready)",
    data=esca_csv_text.encode("utf-8"),
    file_name="well_tops_esca.csv",
    mime="text/csv",
    use_container_width=True,
)

with st.expander("Preview Raw CSV (ESCA Ready)"):
    st.code(esca_csv_text, language="csv")
 continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({
            "WELL": well,
            "TOPS": top_name,
            "MD": round(float(final_md), 2),
            "SOURCE": src,
        })

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada baris `WELL, TOPS, MD` yang dihasilkan. Cek tabel diagnostik atau ubah mode fallback.")
    st.stop()

st.subheader("Review & Edit (`WELL`, `TOPS`, `MD`)")
edited = st.data_editor(
    out_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
        "SOURCE": st.column_config.TextColumn("SOURCE"),
    },
)

export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = pd.to_numeric(export_df["MD"], errors="coerce").round(2)
export_df = export_df.dropna(subset=["MD"])

csv_text = export_df.to_csv(index=False, lineterminator="\n")
csv_bytes = csv_text.encode("utf-8")

st.divider()
dl1, dl2 = st.columns([2, 1])
with dl1:
    out_name = st.text_input("Nama File CSV Standar", value="well_tops.csv")
    if not out_name.endswith(".csv"):
        out_name += ".csv"
with dl2:
    st.write("")
    st.write("")
    st.download_button(
        "📥 Download CSV Standar",
        data=csv_bytes,
        file_name=out_name,
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

st.subheader("Export Khusus ESCA")
esca_well_map_raw = st.text_area(
    "Override nama WELL (opsional, format: NAMA_LAS=NAMA_ESCA per baris)",
    placeholder="LS Land L.L.C. No. 1-7=WELL_01",
    height=70,
)
well_overrides = {}
for line in esca_well_map_raw.splitlines():
    if "=" in line:
        src_w, dst_w = line.split("=", 1)
        well_overrides[src_w.strip()] = dst_w.strip()

esca_df = export_df.copy()
if well_overrides:
    esca_df["WELL"] = esca_df["WELL"].replace(well_overrides)

esca_df = (
    esca_df.drop_duplicates(subset=["WELL", "TOPS", "MD"])
    .sort_values(by=["WELL", "MD"], ascending=[True, True])
    .reset_index(drop=True)
)

esca_csv_text = esca_df.to_csv(index=False, lineterminator="\n")
st.download_button(
    "📥 Download CSV (ESCA Ready)",
    data=esca_csv_text.encode("utf-8"),
    file_name="well_tops_esca.csv",
    mime="text/csv",
    use_container_width=True,
)

with st.expander("Preview Raw CSV (ESCA Ready)"):
    st.code(esca_csv_text, language="csv")          continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({
            "WELL": well,
            "TOPS": top_name,
            "MD": round(float(final_md), 2),
            "SOURCE": src,
        })

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada baris `WELL, TOPS, MD` yang dihasilkan. Cek tabel diagnostik atau ubah mode fallback.")
    st.stop()

st.subheader("Review & Edit (`WELL`, `TOPS`, `MD`)")
edited = st.data_editor(
    out_df,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", required=True),
        "SOURCE": st.column_config.TextColumn("SOURCE"),
    },
)

export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["WELL"] = export_df["WELL"].astype(str).str.strip()
export_df["TOPS"] = export_df["TOPS"].astype(str).str.strip()
export_df["MD"] = pd.to_numeric(export_df["MD"], errors="coerce").round(2)
export_df = export_df.dropna(subset=["MD"])

csv_text = export_df.to_csv(index=False)
csv_bytes = csv_text.encode("utf-8")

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
    st.code(csv_text, language="csv")
