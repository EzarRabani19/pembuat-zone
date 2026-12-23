import re
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="LAS → Well Tops CSV (Accurate)", layout="wide")
st.title("🎯 LAS → Well Tops CSV (`WELL`, `TOPS`, `MD`)")
st.caption("Prioritas akurasi: baca tops di `.las` (jika ada), cocokan dengan referensi zonasi, validasi rentang MD, dan opsional snap ke gradien kurva.")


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
                    pass
        elif section == "META":
            # Tangkap baris seperti: Z-A_TOP = 550.00 atau TOP_A: 550.0
            m = re.match(r"^([A-Za-z0-9_\-]+)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", line)
            if m:
                embedded_tops.append((m.group(1).strip(), float(m.group(2))))

    if not rows:
        return {"well": well_name, "df": pd.DataFrame(), "embedded_tops": embedded_tops, "null": null_val}

    max_cols = max(len(r) for r in rows)
    padded = [r + [np.nan] * (max_cols - len(r)) for r in rows]
    cols = curves[:max_cols] if len(curves) >= max_cols else (
        curves + [f"CURVE_{i}" for i in range(len(curves), max_cols)]
    )
    df = pd.DataFrame(padded, columns=cols)
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df.loc[np.isclose(df[c], null_val, atol=1e-4), c] = np.nan

    return {"well": well_name, "df": df, "embedded_tops": embedded_tops, "null": null_val}


def snap_md_to_gradient(df: pd.DataFrame, target_md: float, tol: float) -> float:
    if df.empty or tol <= 0:
        return target_md
    depth_col = df.columns[0]
    sub = df.dropna(subset=[depth_col]).sort_values(by=depth_col)
    depths = sub[depth_col].to_numpy(dtype=float)
    mask = np.abs(depths - target_md) <= tol
    if mask.sum() < 3:
        return target_md

    # Skor gradien gabungan dari kurva numerik yang tersedia (selain depth)
    scores = np.zeros_like(depths)
    used = 0
    for c in sub.columns[1:]:
        vals = sub[c].interpolate(limit_direction="both").to_numpy(dtype=float)
        if np.all(np.isnan(vals)):
            continue
        smooth = pd.Series(vals).rolling(5, min_periods=1, center=True).median().to_numpy()
        grad = np.abs(np.gradient(smooth, depths, edge_order=1))
        scale = np.nanpercentile(grad, 95) or 1.0
        scores += np.nan_to_num(grad / scale, nan=0.0)
        used += 1

    if used == 0:
        return target_md

    cand_idx = np.where(mask)[0]
    best_i = cand_idx[int(np.argmax(scores[cand_idx]))]
    return float(depths[best_i])


las_files = st.file_uploader("1. Upload file `.las`", type=["las"], accept_multiple_files=True)
ref_file = st.file_uploader("2. (Disarankan) Upload referensi tops CSV/XLSX (kolom `WELL`, `TOPS`, `MD`)", type=["csv", "xlsx"])

c1, c2, c3 = st.columns(3)
with c1:
    strict_range = st.checkbox("Filter MD di luar rentang LAS", value=True)
with c2:
    enable_snap = st.checkbox("Snap MD ke gradien kurva terdekat", value=False)
with c3:
    snap_tol = st.number_input("Radius snap (±m)", min_value=0.5, max_value=50.0, value=3.0, step=0.5, disabled=not enable_snap)

if not las_files:
    st.stop()

parsed = [parse_las(f.getvalue(), f.name) for f in las_files]
well_map = {p["well"]: p for p in parsed}

ref_df = None
if ref_file is not None:
    ref_df = pd.read_csv(ref_file) if ref_file.name.lower().endswith(".csv") else pd.read_excel(ref_file)
    ref_df.columns = [str(c).strip().upper() for c in ref_df.columns]

rows_out = []
for p in parsed:
    well = p["well"]
    df = p["df"]
    depth_col = df.columns[0] if not df.empty else None
    min_md = float(df[depth_col].min()) if depth_col and not df[depth_col].dropna().empty else None
    max_md = float(df[depth_col].max()) if depth_col and not df[depth_col].dropna().empty else None

    candidates = []
    if ref_df is not None and {"WELL", "TOPS", "MD"}.issubset(ref_df.columns):
        sub_ref = ref_df[ref_df["WELL"].astype(str).str.strip() == well]
        for _, r in sub_ref.iterrows():
            candidates.append((str(r["TOPS"]).strip(), float(r["MD"]), "REF_TABLE"))
    elif p["embedded_tops"]:
        for name, md in p["embedded_tops"]:
            candidates.append((name, float(md), "LAS_META"))

    for top_name, md_val, src in candidates:
        if strict_range and min_md is not None and max_md is not None:
            if not (min_md <= md_val <= max_md):
                continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({"WELL": well, "TOPS": top_name, "MD": round(final_md, 2), "SOURCE": src})

out_df = pd.DataFrame(rows_out, columns=["WELL", "TOPS", "MD", "SOURCE"])
if out_df.empty:
    st.warning("Belum ada tops akurat yang cocok. Upload file referensi `WELL,TOPS,MD` (atau cek kesamaan nama `WELL` dengan header `.las`).")
    st.stop()

st.subheader("Review Hasil (edit jika perlu)")
edited = st.data_editor(out_df, num_rows="dynamic", use_container_width=True, hide_index=True)

# Export persis 3 kolom: WELL, TOPS, MD (2 desimal)
export_df = edited[["WELL", "TOPS", "MD"]].dropna().copy()
export_df["MD"] = export_df["MD"].astype(float).map(lambda x: f"{x:.2f}")
csv_bytes = export_df.to_csv(index=False).encode("utf-8")

st.download_button("📥 Download CSV (WELL, TOPS, MD)", csv_bytes, "well_tops.csv", "text/csv", type="primary")
