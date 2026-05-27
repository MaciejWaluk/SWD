import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from constants import CLASS_COLORS
from helpers.classifiers import (
    clf_prepare, clf_majority_vote,
    knn_predict, knn_loo,
    nb_fit, nb_predict, nb_loo,
    dt_build, dt_predict_single, dt_loo,
    rf_fit, rf_predict_single, rf_loo,
    lr_fit_ovr, lr_predict_single, lr_loo,
)


def render():
    st.markdown("# 🤖 Klasyfikacja")

    if st.session_state.df is None:
        st.info("⬅️ Najpierw wczytaj dane w zakładce **Wczytaj dane**.")
        st.stop()

    df = st.session_state.df.copy()
    all_cols = df.columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(all_cols) < 2:
        st.error("Dane muszą mieć co najmniej 2 kolumny (atrybuty + klasa decyzyjna).")
        st.stop()

    # ── Konfiguracja ──
    cfg_col1, cfg_col2 = st.columns([2, 2])
    with cfg_col1:
        target_col = st.selectbox(
            "Kolumna decyzyjna (klasa)", all_cols,
            index=len(all_cols) - 1, key="clf_target_select",
        )
    with cfg_col2:
        mode = st.radio(
            "Tryb pracy",
            ["Klasyfikacja nowego obiektu", "Ocena jakości (LOO)"],
            horizontal=True, key="clf_mode_radio",
        )

    if mode != st.session_state.clf_mode_last:
        st.session_state.clf_ran = False
        st.session_state.clf_results = {}
        st.session_state.clf_loo_results = {}
        st.session_state.clf_mode_last = mode

    feature_cols = [c for c in num_cols if c != target_col]
    if not feature_cols:
        st.error("Brak kolumn numerycznych do użycia jako atrybuty.")
        st.stop()

    X_full, y_full = clf_prepare(df, target_col)
    if len(X_full) < 2:
        st.error("Za mało wierszy danych (minimum 2).")
        st.stop()
    unique_classes = sorted(y_full.unique(), key=str)
    if len(unique_classes) < 2:
        st.error(f"Dane zawierają tylko jedną klasę: **{unique_classes[0]}**. Wymagane co najmniej 2.")
        st.stop()

    dropped = len(df) - len(X_full)
    if dropped > 0:
        st.warning(f"Odrzucono {dropped} wierszy z brakującymi wartościami (NaN).")

    CLF_NAMES = ["k-NN", "Naive Bayes", "Drzewo decyzyjne", "Random Forest", "Regresja logistyczna"]

    tab_params, tab_run, tab_results = st.tabs(["⚙️ Parametry", "▶ Uruchom", "📊 Wyniki"])

    # ── TAB: Parametry ──
    with tab_params:
        active_methods = st.multiselect(
            "Aktywne metody klasyfikacji", CLF_NAMES,
            default=CLF_NAMES, key="clf_active_methods",
        )

        with st.expander("k-NN", expanded="k-NN" in (active_methods or CLF_NAMES)):
            knn_k = st.slider("k (liczba sąsiadów)", 1, min(20, max(1, len(X_full) - 1)), 3, key="clf_knn_k")
            knn_dist = st.radio("Metryka odległości", ["euklidesowa", "manhattan"],
                                horizontal=True, key="clf_knn_dist")

        with st.expander("Naive Bayes", expanded="Naive Bayes" in (active_methods or CLF_NAMES)):
            nb_eps = st.number_input("Epsilon (stabilizacja wariancji)", min_value=0.0,
                                     value=1e-6, format="%.2e", key="clf_nb_eps")

        with st.expander("Drzewo decyzyjne", expanded="Drzewo decyzyjne" in (active_methods or CLF_NAMES)):
            dt_depth = st.slider("Maksymalna głębokość", 1, 20, 5, key="clf_dt_depth")
            dt_min_split = st.slider("Min. obiektów do podziału węzła", 2, 20, 2, key="clf_dt_min_split")

        with st.expander("Random Forest", expanded="Random Forest" in (active_methods or CLF_NAMES)):
            rf_trees = st.slider("Liczba drzew", 3, 30, 10, key="clf_rf_trees")
            rf_depth = st.slider("Maksymalna głębokość drzewa", 1, 15, 4, key="clf_rf_depth")
            rf_min_split = st.slider("Min. obiektów do podziału węzła", 2, 20, 2, key="clf_rf_min_split")

        with st.expander("Regresja logistyczna", expanded="Regresja logistyczna" in (active_methods or CLF_NAMES)):
            lr_rate = st.number_input("Współczynnik uczenia (η)", min_value=0.0001, max_value=1.0,
                                      value=0.1, format="%.4f", key="clf_lr_lr")
            lr_iters = st.number_input("Liczba iteracji", min_value=10, max_value=5000,
                                       value=500, step=50, key="clf_lr_iters")
            lr_tol = st.number_input("Tolerancja zbieżności", min_value=1e-8, max_value=0.1,
                                     value=1e-4, format="%.1e", key="clf_lr_tol")

    # ── TAB: Uruchom ──
    with tab_run:
        if not active_methods:
            st.warning("Wybierz co najmniej jedną metodę w zakładce ⚙️ Parametry.")
        elif mode == "Klasyfikacja nowego obiektu":
            st.markdown("### Nowy obiekt do klasyfikacji")
            st.markdown("Wprowadź wartości atrybutów numerycznych:")
            new_obj = {}
            feat_list = X_full.columns.tolist()
            rows = [feat_list[i:i+4] for i in range(0, len(feat_list), 4)]
            for row_feats in rows:
                st_cols = st.columns(len(row_feats))
                for sc, fc in zip(st_cols, row_feats):
                    with sc:
                        default_val = float(X_full[fc].median())
                        new_obj[fc] = st.number_input(fc, value=default_val, key=f"clf_new_obj_{fc}")

            if st.button("▶ Klasyfikuj obiekt", key="clf_run_btn", use_container_width=False):
                x_new = [new_obj[fc] for fc in feat_list]
                results = {}
                details = {}
                try:
                    if "k-NN" in active_methods:
                        pred, det = knn_predict(X_full, y_full, x_new, knn_k, knn_dist)
                        results["k-NN"] = pred
                        details["k-NN"] = f"Głosy: {det['votes']}"
                    if "Naive Bayes" in active_methods:
                        model_nb = nb_fit(X_full, y_full, nb_eps)
                        pred, det = nb_predict(model_nb, x_new)
                        results["Naive Bayes"] = pred
                        best_score = max(det["log_scores"].values())
                        details["Naive Bayes"] = f"log-score: {best_score:.3f}"
                    if "Drzewo decyzyjne" in active_methods:
                        tree = dt_build(X_full, y_full, dt_depth, dt_min_split)
                        pred = dt_predict_single(tree, dict(zip(feat_list, x_new)))
                        results["Drzewo decyzyjne"] = pred
                        details["Drzewo decyzyjne"] = f"głębokość maks.: {dt_depth}"
                    if "Random Forest" in active_methods:
                        trees = rf_fit(X_full, y_full, rf_trees, rf_depth, rf_min_split)
                        pred, det = rf_predict_single(trees, dict(zip(feat_list, x_new)))
                        results["Random Forest"] = pred
                        details["Random Forest"] = f"Głosy drzew: {det['votes']}"
                    if "Regresja logistyczna" in active_methods:
                        model_lr = lr_fit_ovr(X_full, y_full, lr_rate, int(lr_iters), lr_tol)
                        pred, det = lr_predict_single(model_lr, x_new)
                        results["Regresja logistyczna"] = pred
                        scores_str = ", ".join(f"{k}: {v:.3f}" for k, v in det["scores"].items())
                        details["Regresja logistyczna"] = f"P: {scores_str}"
                    st.session_state.clf_results = results
                    st.session_state.clf_details = details
                    st.session_state.clf_ran = True
                    st.session_state.clf_mode_last = mode
                    st.success("Klasyfikacja zakończona. Przejdź do zakładki **📊 Wyniki**.")
                except Exception as e:
                    st.error(f"Błąd klasyfikacji: {e}")

        else:  # LOO
            st.markdown("### Ocena jakości metodą Leave-One-Out")
            st.info(f"Zbiór: **{len(X_full)}** obiektów, **{len(feature_cols)}** atrybutów, **{len(unique_classes)}** klas.\n\nLOO dla Random Forest może chwilę potrwać.")
            if st.button("▶ Uruchom ocenę LOO", key="clf_run_btn", use_container_width=False):
                loo_results = {}
                try:
                    with st.spinner("Obliczam LOO..."):
                        if "k-NN" in active_methods:
                            loo_results["k-NN"] = knn_loo(X_full, y_full, knn_k, knn_dist)
                        if "Naive Bayes" in active_methods:
                            loo_results["Naive Bayes"] = nb_loo(X_full, y_full, nb_eps)
                        if "Drzewo decyzyjne" in active_methods:
                            loo_results["Drzewo decyzyjne"] = dt_loo(X_full, y_full, dt_depth, dt_min_split)
                        if "Random Forest" in active_methods:
                            loo_results["Random Forest"] = rf_loo(X_full, y_full, rf_trees, rf_depth, rf_min_split)
                        if "Regresja logistyczna" in active_methods:
                            loo_results["Regresja logistyczna"] = lr_loo(X_full, y_full, lr_rate, int(lr_iters), lr_tol)
                    st.session_state.clf_loo_results = loo_results
                    st.session_state.clf_ran = True
                    st.session_state.clf_mode_last = mode
                    st.success("Ocena LOO zakończona. Przejdź do zakładki **📊 Wyniki**.")
                except Exception as e:
                    st.error(f"Błąd oceny LOO: {e}")

    # ── TAB: Wyniki ──
    with tab_results:
        if not st.session_state.clf_ran or st.session_state.clf_mode_last != mode:
            st.info("Uruchom klasyfikację w zakładce **▶ Uruchom**.")
        elif mode == "Klasyfikacja nowego obiektu" and st.session_state.clf_results:
            results = st.session_state.clf_results
            details = getattr(st.session_state, "clf_details", {})
            st.markdown("### Wyniki klasyfikacji nowego obiektu")
            rows_data = []
            for name in CLF_NAMES:
                if name in results:
                    rows_data.append({
                        "Metoda": name,
                        "Przypisana klasa": str(results[name]),
                        "Szczegóły": details.get(name, ""),
                    })
            st.dataframe(pd.DataFrame(rows_data), hide_index=True, use_container_width=True)

            st.markdown("---")
            st.markdown("### Finalne głosowanie klasyfikatorów")
            winner, grouped = clf_majority_vote(results)
            st.success(f"Obiekt przypisany do klasy: **{winner}**")

            vote_data = {str(cls): len(names) for cls, names in grouped.items()}
            colors_vote = [CLASS_COLORS[i % len(CLASS_COLORS)] for i, cls in enumerate(sorted(vote_data.keys()))]
            fig_v = go.Figure(go.Bar(
                x=list(vote_data.keys()),
                y=list(vote_data.values()),
                marker_color=colors_vote,
                text=list(vote_data.values()),
                textposition="outside",
            ))
            fig_v.update_layout(
                plot_bgcolor="#1a1d26", paper_bgcolor="#0f1117",
                font=dict(family="JetBrains Mono", color="#e8eaf0"),
                xaxis=dict(title="Klasa", gridcolor="#2d3147"),
                yaxis=dict(title="Liczba głosów", gridcolor="#2d3147", dtick=1),
                margin=dict(l=40, r=20, t=30, b=50),
                height=350,
            )
            st.plotly_chart(fig_v, use_container_width=True)

            st.markdown("**Szczegóły głosowania:**")
            for cls, names in sorted(grouped.items(), key=lambda t: str(t[0])):
                st.markdown(f'<span class="metric-pill">**{cls}** ← {", ".join(names)}</span>',
                            unsafe_allow_html=True)

        elif mode == "Ocena jakości (LOO)" and st.session_state.clf_loo_results:
            loo_results = st.session_state.clf_loo_results
            n = len(X_full)
            st.markdown("### Wyniki oceny jakości (Leave-One-Out)")
            rows_data = sorted(loo_results.items(), key=lambda t: -t[1])
            table_rows = []
            for name, acc in rows_data:
                table_rows.append({
                    "Metoda": name,
                    "Dokładność": f"{acc * 100:.1f}%",
                    "Poprawnie / Wszystkich": f"{int(round(acc * n))} / {n}",
                })
            st.dataframe(pd.DataFrame(table_rows), hide_index=True, use_container_width=True)

            methods_sorted = [r["Metoda"] for r in table_rows]
            acc_sorted = [loo_results[m] * 100 for m in methods_sorted]
            colors_loo = [CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(len(methods_sorted))]
            fig_loo = go.Figure(go.Bar(
                x=methods_sorted,
                y=acc_sorted,
                marker_color=colors_loo,
                text=[f"{a:.1f}%" for a in acc_sorted],
                textposition="outside",
            ))
            fig_loo.update_layout(
                plot_bgcolor="#1a1d26", paper_bgcolor="#0f1117",
                font=dict(family="JetBrains Mono", color="#e8eaf0"),
                xaxis=dict(title="Metoda", gridcolor="#2d3147"),
                yaxis=dict(title="Dokładność (%)", gridcolor="#2d3147", range=[0, 110]),
                margin=dict(l=40, r=20, t=30, b=80),
                height=400,
            )
            st.plotly_chart(fig_loo, use_container_width=True)

            best = rows_data[0]
            st.markdown(f'<div class="metric-pill">🏆 Najlepsza metoda: <b>{best[0]}</b> — {best[1]*100:.1f}%</div>',
                        unsafe_allow_html=True)
