# Diet Recommendation System

This project is a VS Code friendly AI/ML diet recommendation system converted from a Colab notebook.

## Project structure

- `app.py` - Streamlit app for entering user details and viewing recommendations
- `src/diet_recommendation/recommender.py` - BMI, calorie, food, and exercise logic
- `data/raw/food_nutrition_dataset.csv` - sample nutrition dataset matching your notebook flow
- `notebooks/` - place your exported Colab notebook here if you want to keep the original

## Run in VS Code

1. Create a virtual environment:

```powershell
python -m venv .venv
```

2. Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Start the app:

```powershell
streamlit run app.py
```

## Current app features

- captures the same user inputs as your notebook
- calculates BMI, BMI category, and ideal weight range
- calculates daily calorie needs and meal calorie split
- trains a Random Forest classifier on food data
- recommends protein, carb, and fat rich foods based on goal and diet
- builds a simple meal plan
- shows exercise suggestions and personalized health tips

## Replace sample data with your real file

Your Colab notebook used `food_nutrition_dataset.xlsx`. This project currently uses a CSV sample file at `data/raw/food_nutrition_dataset.csv`.

If you have the real dataset, replace the sample rows with your original data and keep the same column names.
