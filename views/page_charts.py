import streamlit as st
import numpy as np
import plotly.graph_objects as go
from constants import CLASS_COLORS, CLASS_SYMBOLS


def render():
    st.markdown("# 📊 Wykresy")

    if st.session_state.df is None:
        st.info("⬅️ Najpierw wczytaj dane.")
        st.stop()

    df = st.session_state.df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    all_cols = df.columns.tolist()

    g1, g2 = st.tabs(["Wykres 2D", "Wykres 3D"])

    # ── WYKRES 2D ──
    with g1:
        st.markdown("### Wykres rozrzutu 2D")
        if len(num_cols) < 2:
            st.warning("Potrzebne co najmniej 2 kolumny numeryczne.")
        else:
            col_a3, col_b3, col_c3 = st.columns(3)
            with col_a3:
                x_col = st.selectbox("Oś X", num_cols, key="2d_x")
            with col_b3:
                y_col = st.selectbox("Oś Y", num_cols, index=min(1, len(num_cols)-1), key="2d_y")
            with col_c3:
                use_class = st.checkbox("Kolory/znaczniki wg klasy", value=False, key="2d_class")
                class_col = None
                if use_class:
                    class_col = st.selectbox("Kolumna klas", all_cols, key="2d_class_col")

            fig = go.Figure()

            if use_class and class_col:
                classes = df[class_col].unique()
                for i, cls in enumerate(sorted(classes, key=str)):
                    idx = i % len(CLASS_COLORS)
                    sub = df[df[class_col] == cls]
                    fig.add_trace(go.Scatter(
                        x=sub[x_col], y=sub[y_col],
                        mode="markers",
                        name=str(cls),
                        marker=dict(
                            color=CLASS_COLORS[idx],
                            symbol=CLASS_SYMBOLS[idx],
                            size=9,
                            line=dict(width=0.5, color="#0f1117"),
                        ),
                    ))
            else:
                fig.add_trace(go.Scatter(
                    x=df[x_col], y=df[y_col],
                    mode="markers",
                    marker=dict(color=CLASS_COLORS[0], size=8, opacity=0.8),
                ))

            fig.update_layout(
                plot_bgcolor="#1a1d26",
                paper_bgcolor="#0f1117",
                font=dict(family="JetBrains Mono", color="#e8eaf0"),
                xaxis=dict(title=x_col, gridcolor="#2d3147", zerolinecolor="#2d3147"),
                yaxis=dict(title=y_col, gridcolor="#2d3147", zerolinecolor="#2d3147"),
                legend=dict(bgcolor="#1a1d26", bordercolor="#2d3147"),
                margin=dict(l=50, r=20, t=30, b=50),
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── WYKRES 3D ──
    with g2:
        st.markdown("### Wykres rozrzutu 3D")
        if len(num_cols) < 3:
            st.warning("Potrzebne co najmniej 3 kolumny numeryczne.")
        else:
            col_a4, col_b4, col_c4, col_d4 = st.columns(4)
            with col_a4:
                x3 = st.selectbox("Oś X", num_cols, key="3d_x")
            with col_b4:
                y3 = st.selectbox("Oś Y", num_cols, index=min(1, len(num_cols)-1), key="3d_y")
            with col_c4:
                z3 = st.selectbox("Oś Z", num_cols, index=min(2, len(num_cols)-1), key="3d_z")
            with col_d4:
                use_class3 = st.checkbox("Kolory wg klasy", value=False, key="3d_class")
                class_col3 = None
                if use_class3:
                    class_col3 = st.selectbox("Kolumna klas", all_cols, key="3d_class_col")

            fig3 = go.Figure()

            if use_class3 and class_col3:
                classes = df[class_col3].unique()
                for i, cls in enumerate(sorted(classes, key=str)):
                    idx = i % len(CLASS_COLORS)
                    sub = df[df[class_col3] == cls]
                    fig3.add_trace(go.Scatter3d(
                        x=sub[x3], y=sub[y3], z=sub[z3],
                        mode="markers",
                        name=str(cls),
                        marker=dict(
                            color=CLASS_COLORS[idx],
                            symbol="circle",
                            size=5,
                            line=dict(width=0.3, color="#0f1117"),
                        ),
                    ))
            else:
                fig3.add_trace(go.Scatter3d(
                    x=df[x3], y=df[y3], z=df[z3],
                    mode="markers",
                    marker=dict(color=CLASS_COLORS[0], size=4, opacity=0.8),
                ))

            fig3.update_layout(
                paper_bgcolor="#0f1117",
                font=dict(family="JetBrains Mono", color="#e8eaf0"),
                scene=dict(
                    xaxis=dict(title=x3, backgroundcolor="#1a1d26", gridcolor="#2d3147", zerolinecolor="#2d3147"),
                    yaxis=dict(title=y3, backgroundcolor="#1a1d26", gridcolor="#2d3147", zerolinecolor="#2d3147"),
                    zaxis=dict(title=z3, backgroundcolor="#1a1d26", gridcolor="#2d3147", zerolinecolor="#2d3147"),
                    bgcolor="#1a1d26",
                ),
                legend=dict(bgcolor="#1a1d26", bordercolor="#2d3147"),
                margin=dict(l=0, r=0, t=30, b=0),
                height=600,
            )
            st.plotly_chart(fig3, use_container_width=True)
