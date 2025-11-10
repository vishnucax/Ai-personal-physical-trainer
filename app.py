from flask import Flask, render_template_string, request
import pandas as pd
import joblib
import numpy as np
import random
import os

app = Flask(__name__)

# ===============================
# FILE PATHS
# ===============================
MODEL_PATH = r"C:\Users\vishn\Downloads\AI Fitness Trainer\Models\fitness_readiness_predictor.joblib"
WORKOUT_PATH = r"C:\Users\vishn\Downloads\AI Fitness Trainer\Processed\clean_workout_library_final_overload.csv"
FOOD_PATH = r"C:\Users\vishn\Downloads\AI Fitness Trainer\Processed\Indian_Food_Nutrition_Final_25000.csv"

# ===============================
# LOAD MODEL & DATA
# ===============================
def safe_load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"⚠️ Model load failed: {e}")
        return None

def safe_load_csv(path):
    try:
        df = pd.read_csv(path)
        df.fillna("Unknown", inplace=True)
        return df
    except Exception as e:
        print(f"⚠️ Could not load {path}: {e}")
        return pd.DataFrame()

model = safe_load_model()
workout_lib = safe_load_csv(WORKOUT_PATH)
food_data = safe_load_csv(FOOD_PATH)

# ===============================
# AI PREDICTION & PLANNING
# ===============================
def predict_readiness(age, sex, height_cm, weight_kg, steps_day, sleep_hours, goal):
    if model is None:
        return random.uniform(70, 90)
    df = pd.DataFrame([[age, 1 if sex.lower() == "male" else 0, height_cm, weight_kg, steps_day, sleep_hours]],
                      columns=["age_x", "sex", "height_cm", "weight_kg", "steps_day", "sleep_hours"])
    try:
        score = model.predict(df)[0]
    except Exception:
        score = random.uniform(70, 90)
    return round(float(score), 2)

def generate_workout(goal):
    if workout_lib.empty:
        return "Full Body", ["No data available"]
    focus_groups = {
        "bulking": ["Chest", "Triceps"],
        "cutting": ["Legs", "Shoulders"],
        "maintenance": ["Back", "Biceps"],
        "fat loss": ["Full Body", "Cardio"]
    }
    focus = random.choice(focus_groups.get(goal.lower(), ["Full Body"]))
    sample = workout_lib.sample(5)
    workouts = []
    for _, row in sample.iterrows():
        name = row.get("exercise_name", "Unknown")
        equip = row.get("equipment", "Bodyweight")
        sets = int(row.get("sets", 4))
        reps = int(row.get("reps", 10))
        weight = row.get("weight_kg", 0)
        weight_text = "Bodyweight" if weight == 0 or weight == "Unknown" else f"{weight:.1f} kg"
        workouts.append(f"{name} ({equip}) — {sets}x{reps} @ {weight_text}")
    return focus, workouts

def generate_diet(goal):
    if food_data.empty:
        return {"Breakfast": "Oats + Milk", "Lunch": "Rice + Dal", "Dinner": "Chapati + Veg Curry"}, {
            "Calories": 1800, "Protein": 75, "Carbs": 200, "Fat": 50
        }
    meals = {
        "Breakfast": ", ".join(food_data.sample(2)["Dish Name"]),
        "Lunch": ", ".join(food_data.sample(2)["Dish Name"]),
        "Dinner": ", ".join(food_data.sample(2)["Dish Name"]),
    }
    macros = {
        "Calories": round(float(food_data["Calories (kcal)"].sample(6).sum()), 1),
        "Protein": round(float(food_data["Protein (g)"].sample(6).sum()), 1),
        "Carbs": round(float(food_data["Carbs (g)"].sample(6).sum()), 1),
        "Fat": round(float(food_data["Fat (g)"].sample(6).sum()), 1)
    }
    return meals, macros

# ===============================
# HTML TEMPLATE
# ===============================
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>🏋️ AI Fitness Trainer</title>
    <style>
        body { font-family: 'Segoe UI', Arial; background: #f8f9fa; padding: 40px; color: #222; }
        .card { background: #fff; border-radius: 12px; padding: 30px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); max-width: 800px; margin: auto; }
        h1 { text-align: center; }
        input, select { width: 100%; padding: 8px; margin-top: 5px; border-radius: 6px; border: 1px solid #ccc; }
        label { margin-top: 10px; display: block; font-weight: bold; }
        button { margin-top: 20px; width: 100%; padding: 10px; background: #007bff; border: none; color: white; border-radius: 6px; cursor: pointer; font-size: 16px; }
        button:hover { background: #0056b3; }
        .result { background: #fff3cd; padding: 25px; border-radius: 10px; margin-top: 25px; }
        .result h2, h3 { margin: 10px 0; }
        .macros { background: #d4edda; padding: 10px; border-radius: 6px; margin-top: 15px; }
        ul { margin-top: 10px; }
    </style>
</head>
<body>
<div class="card">
    <h1>🏋️ AI Fitness Trainer</h1>
    <form method="POST">
        <label>Age:</label><input type="number" name="age" required>
        <label>Sex:</label><select name="sex"><option>Male</option><option>Female</option></select>
        <label>Height (cm):</label><input type="number" name="height_cm" required>
        <label>Weight (kg):</label><input type="number" name="weight_kg" required>
        <label>Steps per day:</label><input type="number" name="steps_day" required>
        <label>Sleep (hours):</label><input type="number" name="sleep_hours" required>
        <label>Goal:</label>
        <select name="goal">
            <option>Bulking</option>
            <option>Cutting</option>
            <option>Maintenance</option>
            <option>Fat Loss</option>
        </select>
        <button type="submit">Generate Plan</button>
    </form>

    {% if result %}
    <div class="result">
        <h2>🔥 Fitness Readiness: {{ result['score'] }} / 100 ({{ result['level'] }})</h2>
        <h3>🏋️ Focus: {{ result['focus'] }}</h3>
        <ul>
            {% for w in result['workouts'] %}
            <li>{{ w }}</li>
            {% endfor %}
        </ul>

        <h3>🍽️ Diet Plan:</h3>
        <p><b>Breakfast:</b> {{ result['meals']['Breakfast'] }}</p>
        <p><b>Lunch:</b> {{ result['meals']['Lunch'] }}</p>
        <p><b>Dinner:</b> {{ result['meals']['Dinner'] }}</p>

        <div class="macros">
            <h3>🥗 Macros:</h3>
            <p>Calories: {{ result['macros']['Calories'] }} kcal</p>
            <p>Protein: {{ result['macros']['Protein'] }} g</p>
            <p>Carbs: {{ result['macros']['Carbs'] }} g</p>
            <p>Fat: {{ result['macros']['Fat'] }} g</p>
        </div>
    </div>
    {% endif %}
</div>
</body>
</html>
"""

# ===============================
# FLASK ROUTE
# ===============================
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        age = int(request.form["age"])
        sex = request.form["sex"]
        height = float(request.form["height_cm"])
        weight = float(request.form["weight_kg"])
        steps = float(request.form["steps_day"])
        sleep = float(request.form["sleep_hours"])
        goal = request.form["goal"]

        score = predict_readiness(age, sex, height, weight, steps, sleep, goal)
        level = "Intense" if score > 90 else "Moderate" if score > 75 else "Low"
        focus, workouts = generate_workout(goal)
        meals, macros = generate_diet(goal)

        result = {
            "score": score,
            "level": level,
            "focus": focus,
            "workouts": workouts,
            "meals": meals,
            "macros": macros,
        }

    return render_template_string(HTML, result=result)

# ===============================
# RUN APP
# ===============================
if __name__ == "__main__":
    app.run(debug=True)
