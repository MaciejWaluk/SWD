import streamlit as st
import pandas as pd
import numpy as np
from helpers.data import parse_text_data


def render():
    st.markdown("# 📂 Wczytywanie danych")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Plik tekstowy", "Excel (.xlsx)", "Wklej z Excela"])

    # ── TAB 1: PLIK TEKSTOWY ──
    with tab1:
        col_a, col_b = st.columns([3, 1])
        with col_a:
            uploaded = st.file_uploader(
                "Wgraj plik (.txt, .csv, .tsv, .dat)",
                type=["txt", "csv", "tsv", "dat"],
            )
        with col_b:
            st.markdown("")
            st.markdown("")
            has_header = st.checkbox("Wiersz nagłówkowy", value=True, key="hdr_file")

        if uploaded:
            text = uploaded.read().decode("utf-8", errors="replace")
            try:
                df = parse_text_data(text, has_header)
                st.session_state.df_original = df.copy()
                st.session_state.df = df.copy()
                st.session_state.df_display = df.copy()
                st.session_state.text_mappings = {}
                st.success(f"✅ Wczytano: {df.shape[0]} wierszy × {df.shape[1]} kolumn")
            except Exception as e:
                st.error(f"Błąd parsowania: {e}")

    # ── TAB 2: EXCEL ──
    with tab2:
        col_a, col_b = st.columns([3, 1])
        with col_a:
            xl_file = st.file_uploader("Wgraj plik Excel (.xlsx, .xls)", type=["xlsx", "xls"], key="xl")
        with col_b:
            st.markdown("")
            st.markdown("")
            has_header_xl = st.checkbox("Wiersz nagłówkowy", value=True, key="hdr_xl")
            sheet_name = st.text_input("Arkusz (nazwa lub numer)", value="0")

        if xl_file:
            try:
                sn = int(sheet_name) if sheet_name.isdigit() else sheet_name
                df = pd.read_excel(xl_file, sheet_name=sn, header=0 if has_header_xl else None)
                if not has_header_xl:
                    df.columns = [f"col_{i+1}" for i in range(df.shape[1])]
                for c in df.columns:
                    try:
                        df[c] = pd.to_numeric(df[c])
                    except (ValueError, TypeError):
                        pass
                st.session_state.df_original = df.copy()
                st.session_state.df = df.copy()
                st.session_state.df_display = df.copy()
                st.session_state.text_mappings = {}
                st.success(f"✅ Wczytano Excel: {df.shape[0]} wierszy × {df.shape[1]} kolumn")
            except Exception as e:
                st.error(f"Błąd: {e}")

    # ── TAB 3: WKLEJ Z EXCELA ──
    with tab3:
        st.markdown("Skopiuj komórki z Excela (Ctrl+C) i wklej poniżej:")
        col_a, col_b = st.columns([3, 1])
        with col_a:
            pasted = st.text_area("Wklej dane tutaj", height=200, placeholder="Kolumna1\tKolumna2\n1\t2\n3\t4")
        with col_b:
            has_header_p = st.checkbox("Wiersz nagłówkowy", value=True, key="hdr_paste")
            st.markdown("")
            if st.button("📥 Wczytaj wklejone", use_container_width=True):
                if pasted.strip():
                    try:
                        df = parse_text_data(pasted, has_header_p)
                        st.session_state.df_original = df.copy()
                        st.session_state.df = df.copy()
                        st.session_state.df_display = df.copy()
                        st.session_state.text_mappings = {}
                        st.success(f"✅ Wczytano: {df.shape[0]} wierszy × {df.shape[1]} kolumn")
                    except Exception as e:
                        st.error(f"Błąd: {e}")

    # ── PODGLĄD DANYCH ──
    if st.session_state.df is not None:
        st.markdown("---")
        st.markdown("### Podgląd i edycja danych")
        st.markdown("*Możesz edytować komórki bezpośrednio w tabeli poniżej.*")

        edited = st.data_editor(
            st.session_state.df,
            use_container_width=True,
            num_rows="dynamic",
            key="main_editor",
        )
        st.session_state.df = edited
        st.session_state.df_display = edited.copy()

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="metric-pill">🧮 Wiersze: {edited.shape[0]}</div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-pill">📐 Kolumny: {edited.shape[1]}</div>', unsafe_allow_html=True)
        with col3:
            num_cols = edited.select_dtypes(include=[np.number]).shape[1]
            st.markdown(f'<div class="metric-pill">🔢 Numeryczne: {num_cols}</div>', unsafe_allow_html=True)

        st.markdown("")
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            if st.button("↩️ Przywróć oryginalne dane"):
                st.session_state.df = st.session_state.df_original.copy()
                st.session_state.df_display = st.session_state.df_original.copy()
                st.session_state.text_mappings = {}
                st.rerun()
        with col_r2:
            csv = edited.to_csv(index=False).encode("utf-8")
            st.download_button("💾 Pobierz CSV", csv, "dane.csv", "text/csv")
