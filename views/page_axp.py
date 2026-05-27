import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from constants import CLASS_COLORS, CLASS_SYMBOLS
from helpers.hyperplanes import axp_prepare, axp_fit, axp_check_separability


def render():
    df = st.session_state.df
    if df is None:
        st.info("Najpierw wczytaj dane w zakładce 📂 Wczytaj dane.")
        st.stop()

    st.markdown("# 🔬 Klasyfikator własny")
    st.markdown("---")

    col_cfg1, col_cfg2 = st.columns([2, 1])
    with col_cfg1:
        axp_target = st.selectbox(
            "Kolumna decyzyjna",
            df.columns.tolist(),
            index=len(df.columns) - 1,
            key="axp_target_select",
        )
    X_full, y_full = axp_prepare(df, axp_target)
    n_dropped = len(df) - len(X_full)
    with col_cfg2:
        st.caption(f"Dane: {len(X_full)} wierszy · {X_full.shape[1]} atrybut(ów)")
        if n_dropped > 0:
            st.caption(f"Odrzucono {n_dropped} wierszy z NaN")

    if len(X_full) < 2:
        st.error("Za mało danych (minimum 2 wiersze).")
        st.stop()
    if y_full.nunique() < 2:
        st.error("Wymagane co najmniej 2 klasy w kolumnie decyzyjnej.")
        st.stop()
    if X_full.shape[1] < 1:
        st.error("Brak kolumn numerycznych do użycia jako atrybuty.")
        st.stop()

    tab_params, tab_run, tab_results = st.tabs(["⚙️ Parametry", "▶ Uruchom", "📊 Wyniki"])

    with tab_params:
        st.info(
            "Algorytm iteracyjnie szuka hiperpłaszczyzn równoległych do osi, "
            "które oddzielają jak najwięcej elementów jednej klasy. "
            "Każdy obszar przestrzeni opisany jest wektorem binarnym."
        )
        axp_max_iters = st.slider(
            "Maks. iteracji (hiperpłaszczyzn)", 5, 200, 50, key="axp_max_iters"
        )
        st.markdown("**Podgląd atrybutów:**")
        st.dataframe(X_full.head(5), use_container_width=True)

    with tab_run:
        if st.button("▶ Uruchom algorytm hiperpłaszczyzn", key="axp_run_btn"):
            with st.spinner("Szukam hiperpłaszczyzn..."):
                hyperplanes, codes, remaining, hit_limit = axp_fit(X_full, y_full, max_iters=axp_max_iters)
            st.session_state.axp_hyperplanes = hyperplanes
            st.session_state.axp_codes = codes
            st.session_state.axp_X = X_full
            st.session_state.axp_y = y_full
            st.session_state.axp_ran = True
            if remaining:
                if hit_limit:
                    st.warning(
                        f"Osiągnięto limit {axp_max_iters} iteracji — "
                        f"{len(remaining)} punktów pozostało nieprzyporządkowanych. "
                        f"Zwiększ limit iteracji w zakładce ⚙️ Parametry."
                    )
                else:
                    st.info(
                        f"Znaleziono {len(hyperplanes)} hiperpłaszczyzn. "
                        f"{len(remaining)} punkt(ów) nie można dalej podzielić "
                        f"(jeden punkt na osi — przypisany do regionu złożonego z samych zer)."
                    )
            else:
                st.success(f"Znaleziono {len(hyperplanes)} hiperpłaszczyzn. Wszystkie punkty przyporządkowane.")

    with tab_results:
        if not st.session_state.axp_ran:
            st.info("Uruchom algorytm w zakładce '▶ Uruchom'.")
            st.stop()

        hyperplanes = st.session_state.axp_hyperplanes
        codes = st.session_state.axp_codes
        X_res = st.session_state.axp_X
        y_res = st.session_state.axp_y

        # Sekcja 1 — Hiperpłaszczyzny
        st.markdown("### Hiperpłaszczyzny")
        if hyperplanes:
            hp_rows = [
                {
                    "Krok": i + 1,
                    "Atrybut": hp["feature"],
                    "Próg": hp["threshold"],
                    "Strona": f"> {hp['threshold']}" if hp["direction"] == "gt" else f"≤ {hp['threshold']}",
                    "Oddzielono punktów": hp["n_separated"],
                    "Dominująca klasa": str(hp["main_class"]),
                }
                for i, hp in enumerate(hyperplanes)
            ]
            st.dataframe(hp_rows, use_container_width=True)
        else:
            st.warning("Nie znaleziono żadnych hiperpłaszczyzn.")

        # Sekcja 2 — Wizualizacja 2D
        if X_res.shape[1] == 2:
            st.markdown("### Wizualizacja podziału przestrzeni")
            col1_name, col2_name = X_res.columns[0], X_res.columns[1]
            fig_axp = go.Figure()
            classes_sorted = sorted(y_res.unique(), key=str)
            for ci, cls in enumerate(classes_sorted):
                mask = y_res == cls
                fig_axp.add_trace(go.Scatter(
                    x=X_res.loc[mask, col1_name],
                    y=X_res.loc[mask, col2_name],
                    mode="markers",
                    name=str(cls),
                    marker=dict(
                        color=CLASS_COLORS[ci % len(CLASS_COLORS)],
                        symbol=CLASS_SYMBOLS[ci % len(CLASS_SYMBOLS)],
                        size=9, line=dict(width=1, color="#ffffff"),
                    ),
                ))
            x_min = float(X_res[col1_name].min())
            x_max = float(X_res[col1_name].max())
            y_min = float(X_res[col2_name].min())
            y_max = float(X_res[col2_name].max())
            x_pad = (x_max - x_min) * 0.1 or 0.5
            y_pad = (y_max - y_min) * 0.1 or 0.5
            colors_hp = ["#ff7675", "#74b9ff", "#55efc4", "#fdcb6e", "#a29bfe",
                         "#fd79a8", "#e17055", "#00cec9"]
            for hi, hp in enumerate(hyperplanes):
                lc = colors_hp[hi % len(colors_hp)]
                lbl = f"H{hi+1}: {hp['feature']} {'>' if hp['direction']=='gt' else '≤'} {hp['threshold']}"
                if hp["feature"] == col1_name:
                    fig_axp.add_shape(
                        type="line",
                        x0=hp["threshold"], x1=hp["threshold"],
                        y0=y_min - y_pad, y1=y_max + y_pad,
                        line=dict(color=lc, width=2, dash="dash"),
                    )
                else:
                    fig_axp.add_shape(
                        type="line",
                        x0=x_min - x_pad, x1=x_max + x_pad,
                        y0=hp["threshold"], y1=hp["threshold"],
                        line=dict(color=lc, width=2, dash="dash"),
                    )
                fig_axp.add_trace(go.Scatter(
                    x=[None], y=[None], mode="lines",
                    name=lbl,
                    line=dict(color=lc, width=2, dash="dash"),
                ))
            fig_axp.update_layout(
                plot_bgcolor="#1a1d26", paper_bgcolor="#0f1117",
                font=dict(family="JetBrains Mono", color="#e8eaf0"),
                xaxis=dict(title=col1_name, gridcolor="#2d3147",
                           range=[x_min - x_pad, x_max + x_pad]),
                yaxis=dict(title=col2_name, gridcolor="#2d3147",
                           range=[y_min - y_pad, y_max + y_pad]),
                legend=dict(bgcolor="#1a1d26", bordercolor="#2d3147"),
                margin=dict(l=40, r=20, t=30, b=40),
                height=500,
            )
            st.plotly_chart(fig_axp, use_container_width=True)

        # Sekcja 3 — Nowy zbiór danych
        st.markdown("### Nowy zbiór danych (wektory binarne)")
        k = len(hyperplanes)
        if k > 0:
            new_df = pd.DataFrame(codes, columns=[f"b{j+1}" for j in range(k)])
            new_df["klasa"] = y_res.values
            st.dataframe(new_df, use_container_width=True)
            csv_text = new_df.to_csv(index=False, sep="\t")
            st.download_button(
                "⬇ Pobierz nowy zbiór (.txt)",
                data=csv_text,
                file_name="nowy_zbior_binarny.txt",
                mime="text/plain",
                key="axp_download_btn",
            )
        else:
            st.warning("Brak danych do wyświetlenia.")

        # Sekcja 4 — Separowalność liniowa
        st.markdown("### Separowalność liniowa")
        if k > 0:
            is_sep, n_conf, mapping = axp_check_separability(codes, y_res)
            if is_sep:
                st.success(
                    "✅ Nowe dane są separowalne liniowo — "
                    "każdy wektor binarny odpowiada dokładnie jednej klasie."
                )
            else:
                st.error(
                    f"❌ Dane NIE są separowalne liniowo — "
                    f"{n_conf} unikalnych wektorów binarnych przypisanych do więcej niż jednej klasy."
                )
            sep_rows = []
            for code_key in sorted(mapping.keys()):
                classes_for_code = mapping[code_key]
                count = sum(1 for c in codes if tuple(c) == code_key)
                sep_rows.append({
                    "Wektor binarny": str(list(code_key)),
                    "Klasy": ", ".join(str(c) for c in sorted(classes_for_code, key=str)),
                    "Punktów": count,
                    "Separowalny": "✅" if len(classes_for_code) == 1 else "❌",
                })
            st.dataframe(sep_rows, use_container_width=True)
