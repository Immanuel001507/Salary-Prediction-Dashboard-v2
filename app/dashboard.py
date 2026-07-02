import streamlit as st
import plotly.express as px
from prediction import get_feature_importance

# Professional color palette used across all charts
BRAND_COLORSCALE = ["#06B6D4", "#4F46E5", "#7C3AED"]

# Solid surface colors — kept in sync with --surface-solid in style.css
# so the chart card background always matches the surrounding UI.
SURFACE_LIGHT = "#FFFFFF"
SURFACE_DARK = "#1E293B"


def _is_dark_theme():
    """
    Detect the currently active Streamlit theme (follows the browser/OS
    preference, or the user's manual Settings > Theme choice).
    Falls back to light if unavailable on older Streamlit versions.
    """
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def _style_chart(fig, height=480):
    """
    Apply a shared, professional theme to every chart in the app —
    automatically switching between light and dark to match the app.
    """

    dark = _is_dark_theme()

    surface = SURFACE_DARK if dark else SURFACE_LIGHT
    text_color = "#F1F5F9" if dark else "#0F172A"
    grid_color = "rgba(148,163,184,0.28)" if dark else "rgba(148,163,184,0.2)"

    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        height=height,
        font=dict(family="Inter, Segoe UI, sans-serif", color=text_color),
        paper_bgcolor=surface,
        plot_bgcolor=surface,
        title_font=dict(size=18, color=text_color),
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=text_color)
        ),
        hoverlabel=dict(
            bgcolor=surface,
            font_size=13,
            font_family="Inter, Segoe UI, sans-serif",
            font_color=text_color,
            bordercolor="#4F46E5"
        )
    )

    fig.update_xaxes(showgrid=True, gridcolor=grid_color, zeroline=False, color=text_color)
    fig.update_yaxes(showgrid=True, gridcolor=grid_color, zeroline=False, color=text_color)


    return fig


def show_dashboard(df, model, feature_columns):

    st.markdown(
        """
        <div class="section-label"><span class="dot"></span> Salary Analytics Dashboard</div>
        """,
        unsafe_allow_html=True
    )

    # =============================
    # Top Metric Cards
    # =============================
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📁 Records", len(df))

    with col2:
        st.metric("💼 Job Roles", df["Job Title"].nunique())

    with col3:
        st.metric("💰 Avg Salary", f"₹{df['Salary'].mean():,.0f}")

    with col4:
        st.metric("🏆 Max Salary", f"₹{df['Salary'].max():,.0f}")

    st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)

    # =============================
    # Tabs
    # =============================
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Salary Distribution",
        "🎓 Education Analysis",
        "💼 Top Paying Jobs",
        "🧠 Feature Importance"
    ])

    # ====================================================
    # Salary Distribution
    # ====================================================
    with tab1:

        fig = px.histogram(
            df,
            x="Salary",
            nbins=30,
            title="Salary Distribution",
            color_discrete_sequence=["#4F46E5"]
        )

        fig.update_traces(marker_line_width=0, opacity=0.9)

        st.plotly_chart(_style_chart(fig, 480), use_container_width=True)

    # ====================================================
    # Education Analysis
    # ====================================================
    with tab2:

        edu = (
            df.groupby("Education Level")["Salary"]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            edu,
            x="Education Level",
            y="Salary",
            color="Salary",
            title="Average Salary by Education",
            color_continuous_scale=BRAND_COLORSCALE
        )

        fig.update_traces(marker_line_width=0)

        st.plotly_chart(_style_chart(fig, 480), use_container_width=True)

    # ====================================================
    # Top Paying Jobs
    # ====================================================
    with tab3:

        jobs = (
            df.groupby("Job Title")["Salary"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        fig = px.bar(
            jobs,
            x="Salary",
            y="Job Title",
            orientation="h",
            color="Salary",
            title="Top 10 Highest Paying Jobs",
            color_continuous_scale=BRAND_COLORSCALE
        )

        fig.update_traces(marker_line_width=0)

        fig.update_layout(yaxis=dict(autorange="reversed"))

        st.plotly_chart(_style_chart(fig, 560), use_container_width=True)

    # ====================================================
    # Feature Importance
    # ====================================================
    with tab4:

        fi = get_feature_importance(
            model,
            feature_columns
        )

        if fi is None:

            st.warning(
                "Your model does not provide feature importance."
            )

        else:

            fig = px.bar(
                fi.head(20),
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                title="Top 20 Most Important Features",
                color_continuous_scale=BRAND_COLORSCALE
            )

            fig.update_traces(marker_line_width=0)

            fig.update_layout(yaxis=dict(autorange="reversed"))

            st.plotly_chart(_style_chart(fig, 620), use_container_width=True)
