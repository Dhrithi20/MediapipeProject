import atexit
import json
import os
from pathlib import Path

import cv2
from flask import (Flask, Response, flash, redirect, render_template, request,
                   session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from pose_analyzer import PoseAnalyzer

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
USER_DB = DATA_DIR / "users.json"

_pose_analyzer = PoseAnalyzer()
_camera = cv2.VideoCapture(0)


def load_users():
    if USER_DB.exists():
        with USER_DB.open("r", encoding="utf-8") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}


def save_users(users):
    USER_DB.parent.mkdir(parents=True, exist_ok=True)
    with USER_DB.open("w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def calculate_bmi(height_cm, weight_kg):
    try:
        height_m = float(height_cm) / 100.0
        weight = float(weight_kg)
        if height_m <= 0 or weight <= 0:
            return None
        return round(weight / (height_m ** 2), 1)
    except (TypeError, ValueError):
        return None


def classify_bmi(bmi):
    if bmi is None:
        return "maintenance"
    if bmi < 18.5:
        return "muscle gain"
    if bmi < 25:
        return "maintenance"
    return "weight loss"


def get_diet_plan(goal):
    goal = (goal or "").lower()
    plans = {
        "weight loss": [
            "Breakfast: Greek yogurt with berries and chia seeds",
            "Snack: Apple with almond butter",
            "Lunch: Grilled chicken salad with mixed greens",
            "Snack: Carrot sticks with hummus",
            "Dinner: Baked salmon, quinoa, and steamed broccoli",
        ],
        "muscle gain": [
            "Breakfast: Oatmeal with banana and peanut butter",
            "Snack: Protein shake with whey and banana",
            "Lunch: Brown rice, grilled chicken, and veggies",
            "Snack: Cottage cheese with pineapple",
            "Dinner: Lean steak, sweet potatoes, and asparagus",
        ],
        "maintenance": [
            "Breakfast: Whole-grain toast with avocado and eggs",
            "Snack: Mixed nuts and fruit",
            "Lunch: Turkey wrap with hummus and veggies",
            "Snack: Yogurt parfait with granola",
            "Dinner: Grilled fish, wild rice, and salad",
        ],
    }
    return plans.get(goal, plans["maintenance"])


def login_required(view_func):
    def wrapper(*args, **kwargs):
        if "user_email" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    wrapper.__name__ = view_func.__name__
    return wrapper


@app.route("/")
def home():
    if "user_email" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("signup"))

        goal = "maintenance"
        height_value = None
        weight_value = None
        bmi = None

        users = load_users()
        if email in users:
            flash("An account with that email already exists.", "warning")
            return redirect(url_for("signup"))

        users[email] = {
            "name": name,
            "password_hash": generate_password_hash(password),
            "goal": goal,
            "height_cm": height_value,
            "weight_kg": weight_value,
            "bmi": bmi,
        }

        save_users(users)
        flash("Account created! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        users = load_users()
        user = users.get(email)

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.", "danger")
            return redirect(url_for("login"))

        session["user_email"] = email
        session["user_name"] = user["name"]
        session["user_goal"] = user.get("goal", "maintenance")
        session["height_cm"] = user.get("height_cm")
        session["weight_kg"] = user.get("weight_kg")
        session["bmi"] = user.get("bmi")
        flash(f"Welcome back, {user['name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        users = load_users()
        if email in users:
            flash("If the email exists, reset instructions have been sent.", "info")
        else:
            flash("If the email exists, reset instructions have been sent.", "info")
        return redirect(url_for("login"))

    return render_template("forgot_password.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    return render_template(
        "dashboard.html",
        name=session.get("user_name", "Athlete"),
        workouts=[
            {
                "id": "curls",
                "title": "Bicep Curls",
                "description": "Track your curl reps and form in real-time.",
            },
            {
                "id": "squats",
                "title": "Squats",
                "description": "Monitor squat depth and posture to avoid injury.",
            },
            {
                "id": "pushups",
                "title": "Push-Ups",
                "description": "Count push-ups and check posture alignment.",
            },
            {
                "id": "all",
                "title": "Full Body Circuit",
                "description": "Cycle through curls, squats, and push-ups with a shared timer.",
            },
        ],
    )


@app.route("/workout/<exercise>")
@login_required
def workout(exercise):
    workout_map = {
        "curls": "Bicep Curls",
        "squats": "Squats",
        "pushups": "Push-Ups",
        "all": "Full Body Circuit",
    }
    instructions_map = {
        "curls": [
            "Stand tall with shoulders relaxed and core engaged.",
            "Start each rep with arms fully extended.",
            "Curl until elbows reach ~90°; squeeze biceps at the top.",
            "Lower slowly to maintain control.",
        ],
        "squats": [
            "Set feet shoulder-width apart, toes slightly out.",
            "Push hips back as if sitting into a chair.",
            "Lower until thighs are parallel to the floor.",
            "Drive through heels to stand tall without locking knees.",
        ],
        "pushups": [
            "Place hands under shoulders and keep body in a straight line.",
            "Lower chest until elbows reach ~90°.",
            "Press back up without letting hips sag.",
            "Keep gaze slightly ahead to maintain neck alignment.",
        ],
        "all": [
            "Alternate between curls, squats, and push-ups every 8-12 reps.",
            "Maintain steady breathing throughout the circuit.",
            "Use the on-screen timer to pace your sets.",
            "Focus on quality reps over speed.",
        ],
    }
    exercise_id = exercise.lower()
    display_name = workout_map.get(exercise_id)
    if not display_name:
        flash("Workout not found.", "warning")
        return redirect(url_for("dashboard"))

    _pose_analyzer.reset()

    return render_template(
        "workout.html",
        workout_name=display_name,
        workout_id=exercise_id,
        instructions=instructions_map.get(exercise_id, []),
    )


@app.route("/diet-plan", methods=["GET", "POST"])
@login_required
def diet_plan():
    users = load_users()
    email = session.get("user_email")
    user = users.get(email, {})

    height_cm = session.get("height_cm", user.get("height_cm"))
    weight_kg = session.get("weight_kg", user.get("weight_kg"))
    bmi = session.get("bmi", user.get("bmi"))

    if request.method == "POST":
        height_cm = request.form.get("height_cm", "").strip()
        weight_kg = request.form.get("weight_kg", "").strip()

        try:
            height_value = round(float(height_cm), 1)
            weight_value = round(float(weight_kg), 1)
        except ValueError:
            flash("Please enter valid numbers for height and weight.", "danger")
            return redirect(url_for("diet_plan"))

        bmi = calculate_bmi(height_value, weight_value)
        if bmi is None:
            flash("Height and weight must be positive numbers.", "danger")
            return redirect(url_for("diet_plan"))

        goal = classify_bmi(bmi)

        session["height_cm"] = height_value
        session["weight_kg"] = weight_value
        session["bmi"] = bmi
        session["user_goal"] = goal

        if email in users:
            users[email]["height_cm"] = height_value
            users[email]["weight_kg"] = weight_value
            users[email]["goal"] = goal
            users[email]["bmi"] = bmi
            save_users(users)

        flash("Measurements updated! Diet plan refreshed.", "success")
    else:
        goal = session.get("user_goal", user.get("goal", "maintenance"))
        if bmi is None:
            bmi = calculate_bmi(height_cm, weight_kg)
        if bmi is not None:
            goal = classify_bmi(bmi)
            session["user_goal"] = goal

    plan = get_diet_plan(session.get("user_goal"))

    return render_template(
        "diet_plan.html",
        height_cm=height_cm,
        weight_kg=weight_kg,
        bmi=bmi,
        goal=session.get("user_goal", "maintenance"),
        diet_plan=plan,
    )


def generate_frames(exercise):
    if not _camera.isOpened():
        raise RuntimeError("Could not open camera.")

    while True:
        success, frame = _camera.read()
        if not success:
            break

        annotated = _pose_analyzer.process(frame, mode=exercise)
        ret, buffer = cv2.imencode(".jpg", annotated)
        if not ret:
            continue

        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.route("/video_feed")
@login_required
def video_feed():
    exercise = request.args.get("exercise", "all").lower()
    if exercise not in ("curls", "squats", "pushups", "all"):
        exercise = "all"
    return Response(
        generate_frames(exercise),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@atexit.register
def cleanup():
    if _camera.isOpened():
        _camera.release()
    _pose_analyzer.close()


if __name__ == "__main__":
    app.run(debug=True)

