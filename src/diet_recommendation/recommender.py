from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
FOOD_EXCEL_PATH = DATA_DIR / "Food_Data_NonVeg_Updated.xlsx"
FOOD_CSV_PATH = DATA_DIR / "food_nutrition_dataset.csv"


def load_food_data() -> pd.DataFrame:
    if FOOD_EXCEL_PATH.exists():
        df = pd.read_excel(FOOD_EXCEL_PATH)
    else:
        df = pd.read_csv(FOOD_CSV_PATH)

    numeric_columns = ["Calories", "Protein", "Carbs", "Fats"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=numeric_columns).copy()


def calculate_bmi_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df["BMI"] = df["Weight_kg"] / ((df["Height_cm"] / 100) ** 2)

    bmi_value = df["BMI"].iloc[0]
    if bmi_value < 18.5:
        category = "Underweight"
    elif bmi_value < 24.9:
        category = "Normal weight"
    elif bmi_value < 29.9:
        category = "Overweight"
    else:
        category = "Obesity"

    df["BMI_Category"] = category
    df["Ideal_Weight_Min"] = 18.5 * ((df["Height_cm"] / 100) ** 2)
    df["Ideal_Weight_Max"] = 24.9 * ((df["Height_cm"] / 100) ** 2)
    return df


def plot_bmi_comparison(df: pd.DataFrame):
    current_bmi = df["BMI"].iloc[0]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        ["Expected Min", "Expected Max"],
        [18.5, 24.9],
        label="Normal BMI Range",
        color="green",
        marker="o",
    )
    axis.plot(
        ["Your BMI"],
        [current_bmi],
        label=f"Your BMI: {current_bmi:.1f}",
        color="purple",
        marker="o",
    )
    axis.set_title("Comparison of Your BMI with Normal BMI Range")
    axis.set_xlabel("BMI Category")
    axis.set_ylabel("BMI Value")
    axis.set_ylim(10, 40)
    axis.grid(True)
    axis.legend()
    return figure


def calculate_calorie_plan(df: pd.DataFrame) -> pd.DataFrame:
    if df["Gender"].iloc[0].lower() == "male":
        bmr = (10 * df["Weight_kg"].iloc[0]) + (6.25 * df["Height_cm"].iloc[0]) - (5 * df["Age"].iloc[0]) + 5
    else:
        bmr = (10 * df["Weight_kg"].iloc[0]) + (6.25 * df["Height_cm"].iloc[0]) - (5 * df["Age"].iloc[0]) - 161

    activity_factor = {
        "light": 1.2,
        "moderate": 1.55,
        "active": 1.75,
    }
    fitness_level = str(df["Fitness_Level"].iloc[0]).lower()
    total_calories = bmr * activity_factor[fitness_level]

    df["Total_Calories"] = total_calories
    df["Breakfast_Calories"] = total_calories * 0.3
    df["Lunch_Calories"] = total_calories * 0.4
    df["Dinner_Calories"] = total_calories * 0.3
    return df


def train_food_model(goal: str, dietary_habit: str) -> dict[str, object]:
    food_data = load_food_data()

    dietary_encoder = LabelEncoder()
    goal_encoder = LabelEncoder()
    category_encoder = LabelEncoder()

    encoded_food = food_data.copy()
    encoded_food["Dietary_Type"] = dietary_encoder.fit_transform(encoded_food["Dietary_Type"])
    encoded_food["Goal"] = goal_encoder.fit_transform(encoded_food["Goal"])
    encoded_food["Category"] = category_encoder.fit_transform(encoded_food["Category"])

    x = encoded_food[["Dietary_Type", "Goal"]]
    y = encoded_food["Category"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(x_train, y_train)

    predicted = classifier.predict(x_test)
    accuracy = accuracy_score(y_test, predicted)

    dietary_label = "Vegetarian" if dietary_habit == "Veg" else "Non-Vegetarian"
    sample_features = pd.DataFrame(
        [{
            "Dietary_Type": dietary_encoder.transform([dietary_label])[0],
            "Goal": goal_encoder.transform([goal])[0],
        }]
    )
    predicted_category_code = classifier.predict(sample_features)[0]
    predicted_category = category_encoder.inverse_transform([predicted_category_code])[0]

    return {
        "accuracy": accuracy,
        "classifier": classifier,
        "predicted_category": predicted_category,
    }


def get_food_recommendations(goal: str, dietary_type: str):
    food_data = load_food_data()
    filtered_food = food_data.copy()

    if dietary_type == "Veg":
        filtered_food = filtered_food[filtered_food["Dietary_Type"] == "Vegetarian"]
    else:
        filtered_food = filtered_food[filtered_food["Dietary_Type"] == "Non-Vegetarian"]

    filtered_food = filtered_food[filtered_food["Goal"] == goal]

    if goal == "Weight Loss":
        filtered_food = filtered_food[(filtered_food["Calories"] <= 300) & (filtered_food["Protein"] >= 10)]
    elif goal == "Weight Gain":
        filtered_food = filtered_food[(filtered_food["Calories"] >= 300) & (filtered_food["Protein"] >= 15)]
    else:
        filtered_food = filtered_food[(filtered_food["Calories"] <= 500) & (filtered_food["Protein"] >= 8)]

    proteins = filtered_food.sort_values(by="Protein", ascending=False).drop_duplicates(subset=["Food_Item"]).head(3)
    carbs = filtered_food.sort_values(by="Carbs", ascending=False).drop_duplicates(subset=["Food_Item"]).head(3)
    fats = filtered_food.sort_values(by="Fats", ascending=False).drop_duplicates(subset=["Food_Item"]).head(3)
    return proteins.reset_index(drop=True), carbs.reset_index(drop=True), fats.reset_index(drop=True)


def create_meal_plan(proteins: pd.DataFrame, carbs: pd.DataFrame, fats: pd.DataFrame) -> dict[str, str]:
    combined_food = pd.concat([proteins, carbs, fats], ignore_index=True).drop_duplicates(subset=["Food_Item"])
    used_items: set[str] = set()

    def select_unique_item(items_df: pd.DataFrame) -> str:
        for item in items_df["Food_Item"]:
            if item not in used_items:
                used_items.add(item)
                return item
        return "Not available"

    return {
        "Breakfast": select_unique_item(combined_food),
        "Lunch": select_unique_item(combined_food),
        "Dinner": select_unique_item(combined_food),
    }


def plot_nutrient_pie_chart(meal_plan: dict[str, str]):
    food_data = load_food_data()
    nutrient_values = {"Protein": 0.0, "Carbs": 0.0, "Fats": 0.0}

    for food_item in meal_plan.values():
        if food_item == "Not available":
            continue
        food_details = food_data[food_data["Food_Item"] == food_item]
        if food_details.empty:
            continue
        nutrient_values["Protein"] += float(food_details["Protein"].iloc[0])
        nutrient_values["Carbs"] += float(food_details["Carbs"].iloc[0])
        nutrient_values["Fats"] += float(food_details["Fats"].iloc[0])

    figure, axis = plt.subplots(figsize=(7, 7))
    axis.pie(
        nutrient_values.values(),
        labels=nutrient_values.keys(),
        colors=["#ff9999", "#66b3ff", "#99ff99"],
        autopct="%1.1f%%",
        startangle=140,
    )
    axis.set_title("Nutrient Distribution in Meal Plan")
    return figure


def exercise_recommendations(goal: str) -> list[str]:
    if goal == "Weight Loss":
        return ["Cardio", "HIIT", "Swimming"]
    if goal == "Weight Gain":
        return ["Weight Training", "Compound Lifts", "Protein Shakes"]
    return ["Yoga", "Pilates", "Moderate Cardio"]


def personalized_suggestions(df: pd.DataFrame) -> list[str]:
    suggestions: list[str] = []
    if float(df["Water_Intake_L"].iloc[0]) < 2.7:
        suggestions.append("Increase water intake to at least 2.7 liters per day.")
    if float(df["Sleep_Hours"].iloc[0]) < 7:
        suggestions.append("Aim for at least 7 to 8 hours of sleep.")
    if str(df["Sleep_Quality"].iloc[0]) == "Poor":
        suggestions.append("Try meditation or a fixed bedtime routine for better sleep.")
    if int(df["Target_Weight_kg"].iloc[0]) < float(df["Ideal_Weight_Min"].iloc[0]):
        suggestions.append("Your target weight is below the healthy range for your height.")
    return suggestions
