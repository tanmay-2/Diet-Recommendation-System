from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.diet_recommendation.recommender import (
    calculate_bmi_metrics,
    calculate_calorie_plan,
    create_meal_plan,
    exercise_recommendations,
    get_food_recommendations,
    personalized_suggestions,
    plot_bmi_comparison,
    plot_nutrient_pie_chart,
    train_food_model,
)


st.set_page_config(
    page_title="Diet Recommendation Studio",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=Manrope:wght@400;500;600;700&display=swap');

        :root {
            --bg: #f7f4ec;
            --paper: rgba(255, 252, 246, 0.78);
            --paper-strong: #fffaf0;
            --ink: #1f2a1f;
            --muted: #5f6f5b;
            --accent: #d96f32;
            --accent-soft: #f5dfb7;
            --leaf: #5d8756;
            --leaf-deep: #2f5d50;
            --line: rgba(47, 93, 80, 0.15);
            --shadow: 0 18px 60px rgba(34, 45, 37, 0.12);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(245, 223, 183, 0.95), transparent 32%),
                radial-gradient(circle at top right, rgba(93, 135, 86, 0.16), transparent 30%),
                linear-gradient(180deg, #f3efe4 0%, #f8f5ee 48%, #f6f2e9 100%);
            color: var(--ink);
            font-family: 'Manrope', sans-serif;
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif !important;
            color: var(--ink);
            letter-spacing: -0.02em;
        }

        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(255, 249, 238, 0.98) 0%, rgba(246, 239, 220, 0.92) 100%);
            border-right: 1px solid rgba(47, 93, 80, 0.10);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] div {
            color: #213126;
        }

        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea,
        [data-testid="stSidebar"] [data-baseweb="select"] * {
            color: #213126 !important;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .glass-panel {
            background: var(--paper);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.65);
            box-shadow: var(--shadow);
            border-radius: 28px;
            padding: 1.4rem;
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            border-radius: 32px;
            padding: 2.6rem;
            margin-bottom: 1.2rem;
            border: 1px solid rgba(47, 93, 80, 0.08);
            background:
                linear-gradient(135deg, rgba(255, 250, 240, 0.86), rgba(246, 236, 212, 0.82)),
                linear-gradient(120deg, rgba(217, 111, 50, 0.10), rgba(93, 135, 86, 0.08));
            box-shadow: var(--shadow);
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            inset: auto -80px -80px auto;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(217, 111, 50, 0.18), transparent 68%);
        }

        .eyebrow {
            display: inline-block;
            padding: 0.45rem 0.8rem;
            border-radius: 999px;
            background: rgba(93, 135, 86, 0.13);
            color: var(--leaf-deep);
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .hero-title {
            font-size: clamp(2.2rem, 4vw, 4.3rem);
            line-height: 0.96;
            margin: 0.9rem 0 0.8rem 0;
            max-width: 9ch;
        }

        .hero-copy {
            color: var(--muted);
            max-width: 42rem;
            font-size: 1rem;
            line-height: 1.7;
            margin-bottom: 0;
        }

        .mini-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 1.4rem;
        }

        .mini-card, .metric-card, .feature-card {
            background: rgba(255, 252, 246, 0.82);
            border: 1px solid rgba(47, 93, 80, 0.10);
            border-radius: 22px;
            box-shadow: 0 10px 28px rgba(34, 45, 37, 0.08);
        }

        .mini-card {
            padding: 1rem;
        }

        .mini-label {
            color: var(--muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.3rem;
        }

        .mini-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--ink);
        }

        .section-title {
            font-size: 1.35rem;
            margin-bottom: 0.2rem;
        }

        .section-copy {
            color: var(--muted);
            margin-bottom: 1rem;
        }

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
        }

        .metric-card {
            padding: 1rem 1.1rem;
        }

        .metric-label {
            color: var(--muted);
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }

        .metric-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--leaf-deep);
            margin-top: 0.25rem;
        }

        .metric-note {
            font-size: 0.92rem;
            color: var(--muted);
            margin-top: 0.4rem;
        }

        .feature-card {
            padding: 1.15rem;
            height: 100%;
        }

        .feature-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.05rem;
            margin-bottom: 0.45rem;
            color: var(--ink);
        }

        .feature-copy {
            color: var(--muted);
            line-height: 1.6;
            margin-bottom: 0;
        }

        .chart-card {
            background: rgba(255, 252, 246, 0.82);
            border: 1px solid rgba(47, 93, 80, 0.10);
            border-radius: 24px;
            box-shadow: 0 10px 28px rgba(34, 45, 37, 0.08);
            padding: 1rem 1rem 0.25rem 1rem;
        }

        .meal-card {
            padding: 1.15rem;
            border-radius: 24px;
            background: linear-gradient(180deg, rgba(255, 250, 240, 0.95), rgba(246, 240, 223, 0.95));
            border: 1px solid rgba(47, 93, 80, 0.08);
            box-shadow: 0 12px 28px rgba(34, 45, 37, 0.08);
            min-height: 150px;
        }

        .meal-step {
            color: var(--accent);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 800;
            font-size: 0.8rem;
            margin-bottom: 0.55rem;
        }

        .meal-name {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.35rem;
            margin-bottom: 0.55rem;
            color: var(--ink);
        }

        .meal-copy {
            color: var(--muted);
            line-height: 1.6;
            margin-bottom: 0;
        }

        .list-card {
            background: rgba(255, 252, 246, 0.85);
            border: 1px solid rgba(47, 93, 80, 0.10);
            border-radius: 24px;
            box-shadow: 0 12px 28px rgba(34, 45, 37, 0.08);
            padding: 1.1rem 1.2rem;
            height: 100%;
        }

        .list-card ul {
            padding-left: 1.1rem;
            margin-bottom: 0;
        }

        .list-card li {
            margin-bottom: 0.45rem;
            color: var(--muted);
        }

        .food-group-label {
            color: var(--leaf-deep);
            font-size: 1rem;
            font-weight: 800;
            margin-bottom: 0.45rem;
        }

        [data-testid="stDataFrame"], .stTable {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid rgba(47, 93, 80, 0.08);
        }

        .empty-state {
            text-align: center;
            padding: 2rem 1.5rem;
            border-radius: 26px;
            background: rgba(255, 252, 246, 0.78);
            border: 1px dashed rgba(47, 93, 80, 0.18);
            color: var(--muted);
            box-shadow: var(--shadow);
        }

        @media (prefers-color-scheme: dark) {
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(217, 111, 50, 0.12), transparent 28%),
                    radial-gradient(circle at top right, rgba(93, 135, 86, 0.12), transparent 28%),
                    linear-gradient(180deg, #101613 0%, #131a16 100%);
                color: #edf4ec;
            }

            .hero-shell,
            .glass-panel,
            .mini-card,
            .metric-card,
            .feature-card,
            .meal-card,
            .list-card,
            .chart-card,
            .empty-state {
                background: rgba(22, 31, 27, 0.92) !important;
                border-color: rgba(204, 225, 205, 0.10) !important;
                box-shadow: 0 14px 34px rgba(0, 0, 0, 0.28);
            }

            .hero-title,
            .section-title,
            .feature-title,
            .meal-name,
            .food-group-label,
            h1, h2, h3, h4,
            .mini-value,
            .metric-value {
                color: #f3f8f2 !important;
            }

            .hero-copy,
            .section-copy,
            .feature-copy,
            .meal-copy,
            .metric-note,
            .mini-label,
            .metric-label,
            .list-card li,
            .empty-state,
            .eyebrow {
                color: #c7d7c9 !important;
            }

            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li,
            [data-testid="stMarkdownContainer"] span,
            .stDataFrame,
            .stTable,
            label,
            .stCaption {
                color: #edf4ec !important;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(20, 28, 24, 0.98) 0%, rgba(24, 33, 28, 0.96) 100%);
                border-right: 1px solid rgba(204, 225, 205, 0.10);
            }

            [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] div,
            [data-testid="stSidebar"] input,
            [data-testid="stSidebar"] textarea,
            [data-testid="stSidebar"] [data-baseweb="select"] * {
                color: #edf4ec !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-shell">
            <div class="eyebrow">Personal Nutrition Studio</div>
            <h1 class="hero-title">Design a diet plan that feels made for you.</h1>
            <p class="hero-copy">
                This version turns the project into a more polished wellness dashboard:
                softer visuals, clearer hierarchy, and recommendation sections that feel
                like a guided experience instead of raw notebook output.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_preview(age: int, goal: str, dietary_habit: str) -> None:
    st.markdown(
        f"""
        <div class="mini-grid">
            <div class="mini-card">
                <div class="mini-label">Profile Lens</div>
                <div class="mini-value">{age} years</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Primary Goal</div>
                <div class="mini-value">{goal}</div>
            </div>
            <div class="mini-card">
                <div class="mini-label">Diet Style</div>
                <div class="mini-value">{dietary_habit}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_cards(calorie_df: pd.DataFrame) -> None:
    row = calorie_df.iloc[0]
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Body Mass Index</div>
                <div class="metric-value">{row['BMI']:.1f}</div>
                <div class="metric-note">{row['BMI_Category']}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Daily Calories</div>
                <div class="metric-value">{row['Total_Calories']:.0f}</div>
                <div class="metric-note">Estimated maintenance target</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Ideal Weight Band</div>
                <div class="metric-value">{row['Ideal_Weight_Min']:.1f}-{row['Ideal_Weight_Max']:.1f} kg</div>
                <div class="metric-note">Healthy range for your height</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_list_card(title: str, items: list[str], empty_message: str) -> None:
    list_markup = "".join(f"<li>{item}</li>" for item in items) if items else f"<li>{empty_message}</li>"
    st.markdown(
        f"""
        <div class="list-card">
            <div class="feature-title">{title}</div>
            <ul>{list_markup}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_meal_plan(meal_plan: dict[str, str]) -> None:
    meal_columns = st.columns(3)
    for column, (meal_name, food_item) in zip(meal_columns, meal_plan.items()):
        with column:
            st.markdown(
                f"""
                <div class="meal-card">
                    <div class="meal-step">{meal_name}</div>
                    <div class="meal-name">{food_item}</div>
                    <p class="meal-copy">
                        Selected to keep the meal plan varied while matching your goal and diet style.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_user_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Age": age,
                "Gender": gender,
                "Height_cm": height,
                "Weight_kg": weight,
                "Fitness_Level": fitness_level,
                "Water_Intake_L": water_intake,
                "Sleep_Hours": sleep_hours,
                "Sleep_Quality": sleep_quality,
                "Dietary_Habit": dietary_habit,
                "Goal": goal,
                "Target_Weight_kg": target_weight,
            }
        ]
    )


inject_styles()

with st.sidebar:
    st.markdown("### Nutrition Controls")
    st.caption("Tune the profile and generate a more polished recommendation dashboard.")
    age = st.slider("Age", min_value=10, max_value=100, value=25)
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
    weight = st.number_input("Weight (kg)", min_value=20, max_value=250, value=65)
    fitness_level = st.selectbox("Fitness Level", ["Light", "Moderate", "Active"], index=1)
    water_intake = st.slider("Water Intake (L)", min_value=0.5, max_value=5.0, value=2.0, step=0.1)
    sleep_hours = st.slider("Sleep Hours", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
    sleep_quality = st.selectbox("Sleep Quality", ["Poor", "Average", "Good"], index=1)
    dietary_habit = st.radio("Diet", ["Veg", "Non-Veg"], horizontal=True)
    goal = st.radio("Goal", ["Weight Loss", "Weight Management", "Weight Gain"])
    target_weight = st.number_input("Target Weight (kg)", min_value=20, max_value=250, value=60)
    submitted = st.button("Generate Recommendation", use_container_width=True)

render_hero()
render_preview(age, goal, dietary_habit)

if submitted:
    user_df = build_user_df()
    bmi_df = calculate_bmi_metrics(user_df.copy())
    calorie_df = calculate_calorie_plan(bmi_df.copy())

    model_info = train_food_model(goal, dietary_habit)
    proteins, carbs, fats = get_food_recommendations(goal, dietary_habit)
    meal_plan = create_meal_plan(proteins, carbs, fats)
    exercise_list = exercise_recommendations(goal)
    suggestions = personalized_suggestions(calorie_df)

    st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Your wellness snapshot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Key signals first, then a deeper view into calories, foods, and coaching ideas.</div>',
        unsafe_allow_html=True,
    )
    render_metric_cards(calorie_df)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Overview")
    chart_spacer_left, chart_col, chart_spacer_right = st.columns([0.4, 1.2, 1.4], gap="large")
    with chart_col:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown("##### Body composition")
        bmi_chart = plot_bmi_comparison(calorie_df)
        bmi_chart.set_size_inches(4.4, 2.6)
        st.pyplot(bmi_chart, use_container_width=False)
        plt.close(bmi_chart)
        st.markdown("</div>", unsafe_allow_html=True)

    profile_col, calories_col = st.columns([1.2, 1], gap="large")
    with profile_col:
        st.markdown("#### Profile table")
        st.dataframe(calorie_df, use_container_width=True, hide_index=True)

    with calories_col:
        st.markdown("#### Calorie rhythm")
        calorie_breakdown = [
            ("Breakfast", calorie_df.loc[0, "Breakfast_Calories"]),
            ("Lunch", calorie_df.loc[0, "Lunch_Calories"]),
            ("Dinner", calorie_df.loc[0, "Dinner_Calories"]),
        ]
        for meal_name, calories in calorie_breakdown:
            st.markdown(
                f"""
                <div class="feature-card" style="margin-bottom:0.8rem;">
                    <div class="feature-title">{meal_name}</div>
                    <p class="feature-copy">{calories:.0f} calories allocated for a balanced day structure.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Recommended food groups")
    if proteins.empty and carbs.empty and fats.empty:
        st.warning("No recommendations found for this goal and diet combination.")
    else:
        food_col1, food_col2, food_col3 = st.columns(3, gap="large")
        with food_col1:
            st.markdown('<div class="food-group-label">Protein picks</div>', unsafe_allow_html=True)
            st.dataframe(proteins[["Food_Item", "Calories", "Protein"]], use_container_width=True, hide_index=True)
        with food_col2:
            st.markdown('<div class="food-group-label">Carb picks</div>', unsafe_allow_html=True)
            st.dataframe(carbs[["Food_Item", "Calories", "Carbs"]], use_container_width=True, hide_index=True)
        with food_col3:
            st.markdown('<div class="food-group-label">Healthy fat picks</div>', unsafe_allow_html=True)
            st.dataframe(fats[["Food_Item", "Calories", "Fats"]], use_container_width=True, hide_index=True)

        st.markdown("#### Meal plan storyboard")
        render_meal_plan(meal_plan)

        nutrient_col, meal_table_col = st.columns([1.05, 0.95], gap="large")
        with nutrient_col:
            st.markdown("#### Nutrient balance")
            nutrient_chart = plot_nutrient_pie_chart(meal_plan)
            st.pyplot(nutrient_chart, use_container_width=True)
            plt.close(nutrient_chart)

        with meal_table_col:
            st.markdown("#### Meal table")
            meal_df = pd.DataFrame(
                [{"Meal": meal_name, "Food Item": food_item} for meal_name, food_item in meal_plan.items()]
            )
            st.table(meal_df)

    st.markdown("#### Coaching")
    insight_col, model_col = st.columns([1.3, 0.7], gap="large")

    with insight_col:
        inner_col1, inner_col2 = st.columns(2, gap="large")
        with inner_col1:
            render_list_card("Recommended exercises", exercise_list, "Keep your current routine steady.")
        with inner_col2:
            render_list_card(
                "Personal suggestions",
                suggestions,
                "Your hydration and sleep habits already look solid.",
            )

    with model_col:
        st.markdown(
            f"""
            <div class="feature-card">
                <div class="feature-title">Model pulse</div>
                <p class="feature-copy">
                    Random Forest accuracy: <strong>{model_info['accuracy']:.2%}</strong><br>
                    Predicted meal category: <strong>{model_info['predicted_category']}</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        """
        <div class="empty-state">
            <h3 style="margin-bottom:0.5rem;">Start with the profile on the left</h3>
            <p style="margin:0;">
                Once you click <strong>Generate Recommendation</strong>, the dashboard will expand into a
                more visual plan with charts, meal cards, and coaching insights.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
