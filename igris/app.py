# app.py
import os
import csv
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required
from werkzeug.security import generate_password_hash, check_password_hash
from train_model import train_model  # ML training function

# --- App Initialization ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'a-very-secret-key-that-you-should-change'

# Database setup
basedir = os.path.abspath(os.path.dirname(__file__))
instance_path = os.path.join(basedir, 'instance')
os.makedirs(instance_path, exist_ok=True)
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(instance_path, "igris.db")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# --- Ensure CSV exists ---
csv_file_path = os.path.join(basedir, "typing_data.csv")
if not os.path.isfile(csv_file_path):
    with open(csv_file_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reaction_time", "accuracy_rate", "decision_consistency", "label"])
    print(f"Created typing_data.csv at {csv_file_path}")

# --- User model ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))  # SQLAlchemy 2.0 style

# --- Routes ---
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            login_user(user)
            flash('Logged in successfully!', 'success')
            return redirect(url_for('enroll'))
        else:
            flash('Invalid username or password', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if User.query.filter_by(username=username).first():
            flash('Username already exists', 'danger')
            return redirect(url_for('register'))
        new_user = User(username=username)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('Logged out successfully.', 'success')
    return redirect(url_for('home'))

@app.route('/enroll')
@login_required
def enroll():
    profile_exists = os.path.isfile(csv_file_path) and os.path.getsize(csv_file_path) > 0
    return render_template('enroll.html', profile_exists=profile_exists)

# --- Corrected Typing Data API ---
@app.route('/api/enroll', methods=['POST'])
@login_required
def api_enroll():
    data = request.get_json()
    print("Received JSON:", data)  # DEBUG

    if not data:
        return jsonify({'status': 'error', 'message': 'No valid typing data received'}), 400

    # --- Case 1: raw keystroke events ---
    if isinstance(data, dict) and 'typing_data' in data:
        typing_data = data['typing_data']
        if not isinstance(typing_data, list) or len(typing_data) < 1:
            return jsonify({'status': 'error', 'message': 'Typing events empty'}), 400

        key_down_times = {}
        hold_times = []

        for event in typing_data:
            key = event.get('key')
            ts = event.get('timestamp')
            action = event.get('action')
            if not key or not ts or not action:
                continue

            if action == 'keydown':
                key_down_times[key] = ts
            elif action == 'keyup' and key in key_down_times:
                hold_times.append(ts - key_down_times[key])
                key_down_times.pop(key)

        if not hold_times:
            return jsonify({'status': 'error', 'message': 'No valid keystroke durations'}), 400

        # Compute features
        reaction_time = sum(hold_times) / len(hold_times)
        accuracy_rate = 1.0
        decision_consistency = 1.0
        label = 1

    # --- Case 2: precomputed features ---
    elif isinstance(data, dict):
        required_keys = ["reaction_time", "accuracy_rate", "decision_consistency", "label"]
        if not all(k in data for k in required_keys):
            return jsonify({'status': 'error', 'message': 'Missing required features'}), 400
        reaction_time = data["reaction_time"]
        accuracy_rate = data["accuracy_rate"]
        decision_consistency = data["decision_consistency"]
        label = data["label"]

    else:
        return jsonify({'status': 'error', 'message': 'Invalid data format'}), 400

    # --- Save to CSV ---
    try:
        with open(csv_file_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([reaction_time, accuracy_rate, decision_consistency, label])
        print(f"Saved enrollment data: {reaction_time}, {accuracy_rate}, {decision_consistency}, {label}")
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Failed to save CSV: {e}'}), 500

    # --- Retrain model ---
    try:
        train_model()
    except Exception as e:
        print("Error retraining model:", e)
        return jsonify({'status': 'error', 'message': 'Enrollment saved but retraining failed'}), 500

    return jsonify({'status': 'success', 'message': 'Enrollment data saved and model retrained!'})

# --- Main Execution ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True)
