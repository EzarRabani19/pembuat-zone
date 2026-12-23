# --- Ganti blok pemrosesan setelah `parsed = [parse_las(...)]` ---
diag_rows = []
for p in parsed:
    df = p["df"]
    dcol = df.columns[0] if not df.empty else None
    diag_rows.append({
        "WELL_LAS": p["well"],
        "MIN_MD": round(float(df[dcol].min()), 2) if dcol and not df[dcol].dropna().empty else None,
        "MAX_MD": round(float(df[dcol].max()), 2) if dcol and not df[dcol].dropna().empty else None,
        "EMBEDDED_TOPS": len(p["embedded_tops"]),
        "CURVES": ", ".join(df.columns[1:6]) if not df.empty else "",
    })

with st.expander("Cek hasil baca header & rentang MD tiap LAS", expanded=True):
    st.dataframe(pd.DataFrame(diag_rows), use_container_width=True, hide_index=True)

fallback_mode = st.selectbox(
    "Jika tidak ada referensi / tidak cocok (fallback)",
    ["Kosongkan (wajib referensi)", "Auto-draft multi-kurva (GR/RHOB/NPHI/DT)", "Template 9 marker proporsional"],
)

def norm_well(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())

ref_norm = None
if ref_df is not None and {"WELL", "TOPS", "MD"}.issubset(ref_df.columns):
    ref_norm = ref_df.copy()
    ref_norm["_WKEY"] = ref_norm["WELL"].astype(str).map(norm_well)

rows_out = []
for p in parsed:
    well = p["well"]
    df = p["df"]
    dcol = df.columns[0] if not df.empty else None
    min_md = float(df[dcol].min()) if dcol and not df[dcol].dropna().empty else None
    max_md = float(df[dcol].max()) if dcol and not df[dcol].dropna().empty else None

    candidates = []
    if ref_norm is not None:
        sub_ref = ref_norm[ref_norm["_WKEY"] == norm_well(well)]
        for _, r in sub_ref.iterrows():
            candidates.append((str(r["TOPS"]).strip(), float(r["MD"]), "REF_TABLE"))
    elif p["embedded_tops"]:
        for name, md in p["embedded_tops"]:
            candidates.append((name, float(md), "LAS_META"))
    elif min_md is not None and max_md is not None and max_md > min_md:
        if fallback_mode == "Template 9 marker proporsional":
            names = ["Z-A_TOP","Z-A_BASE","Z-B_SAND","Z-C_TOP","Z-C_PAY","Z-D_TOP","Z-E_TOP","Z-E_PAY","Z-E_BASE"]
            for name, frac in zip(names, np.linspace(0.0, 0.9, len(names))):
                candidates.append((name, min_md + frac * (max_md - min_md), "TEMPLATE_DRAFT"))
        elif fallback_mode == "Auto-draft multi-kurva (GR/RHOB/NPHI/DT)":
            sub = df.dropna(subset=[dcol]).sort_values(by=dcol)
            depths = sub[dcol].to_numpy(dtype=float)
            score = np.zeros_like(depths)
            for c in sub.columns[1:]:
                if any(k in c.upper() for k in ("GR", "RHOB", "NPHI", "DT", "RT", "ILD")):
                    v = sub[c].interpolate(limit_direction="both").to_numpy(dtype=float)
                    sm = pd.Series(v).rolling(7, min_periods=1, center=True).median().to_numpy()
                    g = np.abs(np.gradient(sm, depths, edge_order=1))
                    score += np.nan_to_num(g / (np.nanpercentile(g, 95) or 1.0), nan=0.0)
            # Ambil 8 puncak gradien terpisah minimal 25 m
            order = np.argsort(score)[::-1]
            picked = []
            for idx in order:
                md_cand = float(depths[idx])
                if all(abs(md_cand - x) >= 25.0 for x in picked):
                    picked.append(md_cand)
                if len(picked) == 8:
                    break
            for i, md_cand in enumerate(sorted(picked), 1):
                candidates.append((f"AUTO_TOP_{i:02d}", md_cand, "AUTO_DRAFT"))

    for top_name, md_val, src in candidates:
        if strict_range and min_md is not None and max_md is not None and not (min_md <= md_val <= max_md):
            continue
        final_md = snap_md_to_gradient(df, md_val, snap_tol) if enable_snap else md_val
        rows_out.append({"WELL": well, "TOPS": top_name, "MD": round(final_md, 2), "SOURCE": src})
