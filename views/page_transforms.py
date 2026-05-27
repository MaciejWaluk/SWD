import streamlit as st
import pandas as pd
import numpy as np
from helpers.data import text_to_numeric, discretize, standardize, rescale, highlight_outliers


def render():
    st.markdown("# 🔢 Transformacje danych")

    if st.session_state.df is None:
        st.info("⬅️ Najpierw wczytaj dane w zakładce **Wczytaj dane**.")
        st.stop()

    df = st.session_state.df.copy()

    t1, t2, t3, t4, t5 = st.tabs([
        "Tekst → Liczby",
        "Dyskretyzacja",
        "Standaryzacja",
        "Zmiana zakresu",
        "Min/Max %",
    ])

    # ── TEKST → LICZBY ──
    with t1:
        st.markdown("### Zamiana danych tekstowych na numeryczne")
        text_cols = [c for c in df.columns if df[c].dtype == object]
        if not text_cols:
            st.info("Brak kolumn tekstowych w danych.")
        else:
            col_sel = st.selectbox("Wybierz kolumnę tekstową", text_cols, key="t2n_col")
            method = st.radio(
                "Metoda kodowania",
                ["Kolejność alfabetyczna", "Kolejność wystąpienia"],
                horizontal=True,
                key="t2n_method",
            )
            st.markdown(f"**Unikalne wartości:** `{', '.join(sorted(df[col_sel].astype(str).unique()))}`")

            if st.button("▶ Zamień", key="btn_t2n"):
                new_df, mapping = text_to_numeric(df, col_sel, method)
                st.session_state.df = new_df
                st.session_state.text_mappings[col_sel] = mapping
                st.success(f"Zamieniono kolumnę **{col_sel}**")
                df = new_df

            if col_sel in st.session_state.text_mappings:
                st.markdown("**Mapowanie:**")
                mdf = pd.DataFrame(
                    list(st.session_state.text_mappings[col_sel].items()),
                    columns=["Etykieta", "Wartość numeryczna"],
                )
                st.dataframe(mdf, hide_index=True, use_container_width=False)

        st.markdown("---")
        st.markdown("### Aktualne dane po transformacji")
        st.dataframe(st.session_state.df, use_container_width=True)

    # ── DYSKRETYZACJA ──
    with t2:
        st.markdown("### Dyskretyzacja zmiennej rzeczywistej")
        st.markdown("""
        Zmienną ciągłą dzielimy na **n równych przedziałów**.

        **Konwencja domykania przedziałów:**
        - Pierwszy przedział: **[min, min+w]** (domknięty obustronnie)
        - Kolejne przedziały: **(min+k·w, min+(k+1)·w]** (domknięte prawostronnie)

        gdzie w = (max − min) / n
        """)

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.info("Brak kolumn numerycznych.")
        else:
            col_disc = st.selectbox("Kolumna", num_cols, key="disc_col")
            n_bins = st.slider("Liczba przedziałów", 2, 20, 5, key="disc_bins")

            vals = df[col_disc].dropna().astype(float)
            min_v, max_v = vals.min(), vals.max()
            w = (max_v - min_v) / n_bins
            st.markdown("**Granice przedziałów:**")
            intervals = []
            for i in range(n_bins):
                lo = min_v + i * w
                hi = min_v + (i + 1) * w
                lb = "[" if i == 0 else "("
                intervals.append(f"Bin {i+1}: {lb}{lo:.4f}, {hi:.4f}]")
            st.code("\n".join(intervals))

            if st.button("▶ Dyskretyzuj", key="btn_disc"):
                new_df = discretize(st.session_state.df, col_disc, n_bins)
                st.session_state.df = new_df
                st.success(f"Dyskretyzacja kolumny **{col_disc}** na {n_bins} przedziałów zakończona.")
                df = new_df

        st.markdown("---")
        st.dataframe(st.session_state.df, use_container_width=True)

    # ── STANDARYZACJA ──
    with t3:
        st.markdown("### Standaryzacja (normalizacja Z-score)")
        st.markdown(r"""
        **Wzór:** $z = \dfrac{x - \bar{x}}{\sigma}$

        gdzie:
        - $\bar{x} = \dfrac{1}{n}\sum_{i=1}^{n} x_i$ – średnia arytmetyczna
        - $\sigma = \sqrt{\dfrac{1}{n}\sum_{i=1}^{n}(x_i - \bar{x})^2}$ – odchylenie standardowe populacji
        """)

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.info("Brak kolumn numerycznych.")
        else:
            cols_std = st.multiselect("Wybierz kolumny do standaryzacji", num_cols, key="std_cols")
            if st.button("▶ Standaryzuj", key="btn_std") and cols_std:
                new_df = st.session_state.df.copy()
                for c in cols_std:
                    new_df = standardize(new_df, c)
                st.session_state.df = new_df
                st.success(f"Standaryzacja zakończona: {cols_std}")
                df = new_df

        st.markdown("---")
        st.dataframe(st.session_state.df, use_container_width=True)

    # ── ZMIANA ZAKRESU ──
    with t4:
        st.markdown("### Zmiana zakresu wartości")
        st.markdown(r"""
        **Wzór:** $x' = a + \dfrac{(x - x_{min})(b - a)}{x_{max} - x_{min}}$

        Liniowe przekształcenie z oryginalnego zakresu $\langle x_{min},\ x_{max}\rangle$ na $\langle a,\ b\rangle$.
        """)

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.info("Brak kolumn numerycznych.")
        else:
            col_rs = st.selectbox("Kolumna", num_cols, key="rs_col")
            col_a2, col_b2 = st.columns(2)
            with col_a2:
                a_val = st.number_input("Nowe minimum (a)", value=0.0, key="rs_a")
            with col_b2:
                b_val = st.number_input("Nowe maksimum (b)", value=1.0, key="rs_b")

            if st.button("▶ Przekształć zakres", key="btn_rs"):
                if a_val >= b_val:
                    st.error("Wartość a musi być mniejsza niż b.")
                else:
                    new_df = rescale(st.session_state.df, col_rs, a_val, b_val)
                    st.session_state.df = new_df
                    st.success(f"Zmieniono zakres kolumny **{col_rs}** na [{a_val}, {b_val}]")
                    df = new_df

        st.markdown("---")
        st.dataframe(st.session_state.df, use_container_width=True)

    # ── MIN/MAX % ──
    with t5:
        st.markdown("### Podświetlanie wartości ekstremalnych")

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            st.info("Brak kolumn numerycznych.")
        else:
            col_hl = st.selectbox("Kolumna", num_cols, key="hl_col")
            pct = st.slider("Procent wartości do zaznaczenia (%)", 1, 50, 10, key="hl_pct")

            min_idx, max_idx = highlight_outliers(st.session_state.df, col_hl, pct)

            col_vals = st.session_state.df[col_hl]
            min_threshold = col_vals.dropna().astype(float).sort_values().iloc[max(0, len(col_vals.dropna()) - 1 - int(np.ceil(len(col_vals.dropna()) * pct / 100)))]

            st.markdown(f"🔵 **Najmniejsze {pct}%** – liczba zaznaczonych: **{len(min_idx)}** wartości")
            st.markdown(f"🔴 **Największe {pct}%** – liczba zaznaczonych: **{len(max_idx)}** wartości")

            # Build styled display
            display_df = st.session_state.df[[col_hl]].copy()

            def styler(row):
                styles = [""] * len(row)
                for i, col in enumerate(display_df.columns):
                    if row.name in min_idx:
                        styles[i] = "background-color: rgba(52,152,219,0.3); color: #74b9ff; font-weight: bold"
                    elif row.name in max_idx:
                        styles[i] = "background-color: rgba(231,76,60,0.3); color: #ff7675; font-weight: bold"
                return styles

            styled = display_df.style.apply(styler, axis=1)
            st.dataframe(styled, use_container_width=True)

            st.markdown("**Pełna tabela z zaznaczeniem:**")
            full_display = st.session_state.df.copy()

            def styler_full(row):
                styles = [""] * len(row)
                col_idx = list(full_display.columns).index(col_hl)
                if row.name in min_idx:
                    styles[col_idx] = "background-color: rgba(52,152,219,0.3); color: #74b9ff; font-weight: bold"
                elif row.name in max_idx:
                    styles[col_idx] = "background-color: rgba(231,76,60,0.3); color: #ff7675; font-weight: bold"
                return styles

            st.dataframe(full_display.style.apply(styler_full, axis=1), use_container_width=True)

    # ── RESET ──
    st.markdown("---")
    if st.button("↩️ Przywróć oryginalne dane (wszystkie transformacje)", use_container_width=False):
        st.session_state.df = st.session_state.df_original.copy()
        st.session_state.text_mappings = {}
        st.rerun()
