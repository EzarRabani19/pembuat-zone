import streamlit as st
import pandas as pd

st.set_page_config(page_title="Well Tops CSV Builder", layout="centered")

st.title("🛠️ Well Tops CSV Generator")
st.caption("Buat dan export file CSV format `WELL, TOPS, MD` untuk import ke ESCA / Petrel / software subsurface.")

# Inisialisasi data awal sesuai template gambar
if "tops_df" not in st.session_state:
    st.session_state.tops_df = pd.DataFrame({
        "WELL": ["WELL-1"] * 9,
        "TOPS": [
            "Z-A_TOP", "Z-A_BASE", "Z-B_SAND",
            "Z-C_TOP", "Z-C_PAY", "Z-D_TOP",
            "Z-E_TOP", "Z-E_PAY", "Z-E_BASE"
        ],
        "MD": [550.00, 650.00, 705.00, 760.00, 795.00, 840.00, 980.00, 1045.00, 1105.00]
    })

# Sidebar untuk aksi cepat
with st.sidebar:
    st.header("⚡ Tambah Cepat (Quick Add)")
    with st.form("quick_add_form", clear_on_submit=True):
        q_well = st.text_input("Nama Well", value="WELL-1")
        q_tops = st.text_input("Nama TOPS", placeholder="contoh: Z-F_TOP")
        q_md = st.number_input("Measured Depth (MD)", min_value=0.0, step=0.5, format="%.2f")
        submitted = st.form_submit_button("Tambahkan Baris")
        
        if submitted:
            if q_well.strip() and q_tops.strip():
                new_row = pd.DataFrame([{"WELL": q_well.strip(), "TOPS": q_tops.strip(), "MD": float(q_md)}])
                st.session_state.tops_df = pd.concat([st.session_state.tops_df, new_row], ignore_index=True)
                st.success(f"Ditambahkan: {q_well} - {q_tops}")
            else:
                st.warning("Nama WELL dan TOPS tidak boleh kosong.")

    st.divider()
    st.subheader("Opsi Tabel")
    if st.button("Urutkan (WELL & MD)", use_container_width=True):
        st.session_state.tops_df = st.session_state.tops_df.sort_values(
            by=["WELL", "MD"], ascending=[True, True]
        ).reset_index(drop=True)
        st.rerun()

    if st.button("Kosongkan Tabel", use_container_width=True):
        st.session_state.tops_df = pd.DataFrame(columns=["WELL", "TOPS", "MD"])
        st.rerun()

# Editor tabel utama
st.subheader("Edit Data Well Tops")
st.info("Tips: Kamu bisa klik dua kali sel untuk mengedit, tambah baris di paling bawah, atau hapus baris dengan memilihnya lalu tekan tombol Delete.")

edited_df = st.data_editor(
    st.session_state.tops_df,
    num_rows="dynamic",
    use_container_width=True,
    column_config={
        "WELL": st.column_config.TextColumn("WELL", required=True),
        "TOPS": st.column_config.TextColumn("TOPS", required=True),
        "MD": st.column_config.NumberColumn("MD", format="%.2f", min_value=0.0, required=True),
    },
    hide_index=True
)

# Sinkronisasi perubahan ke session_state
st.session_state.tops_df = edited_df

# Persiapan export CSV
st.divider()
st.subheader("Export ke CSV")

col1, col2 = st.columns([2, 1])
with col1:
    file_name = st.text_input("Nama File Output", value="well_tops.csv")
with col2:
    st.write("")
    st.write("")
    # Pastikan ekstensi .csv
    if not file_name.endswith(".csv"):
        file_name += ".csv"

# Format MD menjadi 2 angka desimal saat di-export
export_df = edited_df.copy()
export_df = export_df.dropna(subset=["WELL", "TOPS", "MD"])
if not export_df.empty:
    export_df["MD"] = export_df["MD"].astype(float).map(lambda x: f"{x:.2f}")

csv_data = export_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download CSV",
    data=csv_data,
    file_name=file_name,
    mime="text/csv",
    type="primary",
    use_container_width=True,
    disabled=export_df.empty
)

# Preview raw CSV
with st.expander("Lihat Preview Raw CSV"):
    st.code(csv_data.decode("utf-8"), language="csv")
