from flask import Flask, render_template, redirect, url_for, flash, request, session, jsonify
import mysql.connector, os
import numpy as np
# import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os
from PIL import UnidentifiedImageError, Image
from tensorflow.keras.applications.mobilenet import preprocess_input
from werkzeug.utils import secure_filename
import joblib
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import load_img, img_to_array
# import pymysql
import mysql.connector

app = Flask(__name__)
app.secret_key = 'user_info' 






mydb = mysql.connector.connect (
    host ="localhost",
    user="root",
    password="",
    port=3306,
    database='user_info'
)

mycursor = mydb.cursor()

def executionquery(query,values):
    mycursor.execute(query,values)
    mydb.commit()
    return

def retrivequery1(query,values):
    mycursor.execute(query,values)
    data = mycursor.fetchall()
    return data

def retrivequery2(query):
    mycursor.execute(query)
    data = mycursor.fetchall()
    return data



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/register', methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        c_password = request.form['c_password']

        if password == c_password:
            query = "SELECT email FROM users"
            email_data = retrivequery2(query)
            email_data_list = []
            for i in email_data:
                email_data_list.append(i[0])

            if email not in email_data_list:
                query = "INSERT INTO users (name, email, password) VALUES (%s, %s, %s)"
                values = (name, email, password)
                executionquery(query, values)

                return render_template('login.html', message="Successfully Registered!")
            return render_template('register.html', message="This email ID is already exists!")
        return render_template('register.html', message="Conform password is not match!")
    return render_template('register.html')


@app.route('/login', methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form['email']
        password = request.form['password']

        query = "SELECT email FROM users"
        email_data = retrivequery2(query)
        email_data_list = []
        for i in email_data:
            email_data_list.append(i[0])

        if email in email_data_list:
            query = "SELECT * FROM users WHERE email = %s"
            values = (email,)
            password__data = retrivequery1(query, values)
            if password == password__data[0][3]:
                session["user_email"] = email
                session["user_id"] = password__data[0][0]
                session["user_name"] = password__data[0][1]

                return redirect("/home")
            return render_template('login.html', message= "Invalid Password!!")
        return render_template('login.html', message= "This email ID does not exist!")
    return render_template('login.html')



@app.route('/home')
def home():
    return render_template('home.html')


########################################################################################################################
############################################## PREDICTION SECTION #####################################################
########################################################################################################################



# Load models and scaler once at startup
rf_model = joblib.load('vgg19_random_forest.joblib')
scaler = joblib.load('vgg19_scaler.joblib')

base_model = VGG19(weights='imagenet', include_top=False, input_shape=(256, 256, 3))
feature_extractor = Model(inputs=base_model.input, outputs=GlobalAveragePooling2D()(base_model.output))

class_names = ['Avulsion fracture', 'Comminuted fracture', 'Fracture Dislocation',
               'Greenstick fracture', 'Hairline Fracture', 'Impacted fracture',
               'Longitudinal fracture', 'Oblique fracture', 'Pathological fracture',
               'Spiral Fracture']

def preprocess_image(image_path):
    img = load_img(image_path, target_size=(256, 256))
    img_array = img_to_array(img) / 255.0
    return np.expand_dims(img_array, axis=0)

def make_prediction(image_path):
    img = preprocess_image(image_path)
    features = feature_extractor.predict(img)
    features_scaled = scaler.transform(features)
    pred_idx = rf_model.predict(features_scaled)[0]
    
    try:
        probabilities = rf_model.predict_proba(features_scaled)[0]
        confidence = float(max(probabilities))
    except (AttributeError, Exception):
        confidence = 0.85 # Fallback confidence
        
    return class_names[pred_idx], confidence
    
# ===================== REPORT GENERATION ===================== 
import os
import logging
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont

# ================= CONFIG =================
MAX_IMAGE_SIZE = 900   # increased for better balance
BASE_WIDTH = 1200
PADDING = 60

TITLE_COLOR = (0, 0, 0)
SECTION_COLOR = (20, 20, 120)
TEXT_COLOR = (0, 0, 0)
MUTED_COLOR = (100, 100, 100)
LINE_COLOR = (180, 180, 180)

# ================= FRACTURE KNOWLEDGE BASE =================
FRACTURE_INFO = {
    "Avulsion fracture": {
        "severity": "Moderate",
        "description": "An avulsion fracture occurs when a small chunk of bone attached to a tendon or ligament gets pulled away from the main part of the bone. This typically happens during high-energy trauma or sudden, forceful movements.",
        "findings": [
            "Bone fragment detached at ligament/tendon attachment site",
            "Localized cortical disruption observed",
            "Possible soft tissue involvement"
        ],
        "recommendations": [
            "Immobilization recommended (cast or splint)",
            "Orthopedic consultation advised",
            "MRI may be useful for soft tissue evaluation"
        ]
    },
    "Comminuted fracture": {
        "severity": "Severe",
        "description": "A comminuted fracture is a break or splinter of the bone into more than two fragments. Because considerable force and energy is required to fragment bone, fractures of this degree typically occur after high-impact trauma.",
        "findings": [
            "Bone shattered into multiple distinct fragments",
            "Irregular fracture pattern observed",
            "High likelihood of displacement"
        ],
        "recommendations": [
            "Urgent orthopedic intervention required",
            "Surgical fixation may be necessary",
            "CT scan recommended for detailed surgical assessment"
        ]
    },
    "Fracture Dislocation": {
        "severity": "Severe",
        "description": "A fracture dislocation is an injury where a joint becomes dislocated, and one of the bones of the joint has a fracture. This is a complex injury that comprises the stability of the joint.",
        "findings": [
            "Fracture associated with joint dislocation",
            "Misalignment of joint surfaces observed",
            "Likely extensive ligament damage"
        ],
        "recommendations": [
            "Immediate reduction required to restore blood flow",
            "Emergency orthopedic care advised",
            "Post-reduction imaging recommended"
        ]
    },
    "Greenstick fracture": {
        "severity": "Mild",
        "description": "A greenstick fracture occurs when a bone bends and cracks, instead of breaking completely into separate pieces. These primarily occur in children because their bones are softer and more flexible.",
        "findings": [
            "Incomplete fracture with bending of bone",
            "Cortex disrupted on one side only",
            "Common pediatric presentation"
        ],
        "recommendations": [
            "Immobilization with cast or splint recommended",
            "Follow-up imaging advised to monitor healing",
            "Healing typically favorable"
        ]
    },
    "Hairline Fracture": {
        "severity": "Mild",
        "description": "Also known as a stress fracture, a hairline fracture is a small crack or severe bruising within a bone. Most are caused by repetitive stress or force, often from overuse.",
        "findings": [
            "Thin fracture line without displacement",
            "Minimal to no cortical disruption",
            "Often difficult to detect in initial early imaging"
        ],
        "recommendations": [
            "Rest and limited weight-bearing protocol",
            "Repeat imaging if symptoms persist",
            "Monitor for progression"
        ]
    },
    "Impacted fracture": {
        "severity": "Moderate",
        "description": "An impacted fracture occurs when the broken ends of the bone are jammed or driven together by the force of the injury. It is commonly seen in arm fractures and hip fractures.",
        "findings": [
            "Bone fragments driven forcefully into each other",
            "Shortening of bone structure observed",
            "Stable fracture pattern possible"
        ],
        "recommendations": [
            "Immobilization advised to prevent further driven impaction",
            "Orthopedic evaluation recommended",
            "Monitor healing progression closely"
        ]
    },
    "Longitudinal fracture": {
        "severity": "Moderate",
        "description": "A longitudinal fracture is a break that runs along the length of the bone's axis. These fractures are typically caused by trauma striking the bone at an angle.",
        "findings": [
            "Fracture line runs parallel to the bone axis",
            "Possible structural weakening across the shaft",
            "Minimal displacement usually observed"
        ],
        "recommendations": [
            "Immobilization recommended to prevent widening",
            "Avoid stress on the affected limb",
            "Follow-up imaging advised"
        ]
    },
    "Oblique fracture": {
        "severity": "Moderate",
        "description": "An oblique fracture is when the break has a curved or sloped pattern. These fractures are most often the result of sharp, angled blows or twisting injury to the bone.",
        "findings": [
            "Angled fracture line across the bone",
            "Potential instability under axial or twisting stress",
            "Moderate displacement risk affecting alignment"
        ],
        "recommendations": [
            "Immobilization required via cast or brace",
            "Orthopedic consultation advised",
            "Surgical fixation if deemed unstable"
        ]
    },
    "Pathological fracture": {
        "severity": "Severe",
        "description": "A pathological fracture is a bone break caused by an underlying disease that has weakened the bone structure, rather than significant trauma. Common causes include osteoporosis or bone metastasis.",
        "findings": [
            "Fracture occurring in visibly weakened bone",
            "Underlying disease or lesion suspected at fracture site",
            "Abnormal bone density or lytic lesions observed"
        ],
        "recommendations": [
            "Investigate underlying pathology and root cause",
            "Oncology, endocrinology, or medical evaluation required",
            "Advanced imaging (MRI, PET) recommended"
        ]
    },
    "Spiral Fracture": {
        "severity": "Moderate",
        "description": "A spiral fracture occurs when a long bone is torn in half by a twisting force or impact. The fracture line resembles a corkscrew or spiral staircase.",
        "findings": [
            "Spiral-shaped fracture line due to torsion/twisting force",
            "Uniform helical pattern observed around the shaft",
            "Possible soft tissue injury"
        ],
        "recommendations": [
            "Immobilization recommended",
            "Orthopedic consultation advised for alignment",
            "Monitor alignment rigorously during healing"
        ]
    }
}

# ================= HELPERS =================
def load_fonts_a4():
    try:
        title = ImageFont.truetype("arialbd.ttf", 44)
        section = ImageFont.truetype("arialbd.ttf", 28)
        body = ImageFont.truetype("arial.ttf", 24)
        small = ImageFont.truetype("arial.ttf", 18)
    except:
        try:
            title = ImageFont.truetype("Arial Bold.ttf", 44)
            section = ImageFont.truetype("Arial Bold.ttf", 28)
            body = ImageFont.truetype("Arial.ttf", 24)
            small = ImageFont.truetype("Arial.ttf", 18)
        except:
            title = section = body = small = ImageFont.load_default()
    return title, section, body, small

def center_x(draw, text, font, width):
    bbox = draw.textbbox((0, 0), text, font=font)
    return (width - (bbox[2] - bbox[0])) // 2

def wrap(draw, text, font, max_width):
    if not text: return []
    words = text.split()
    lines, line = [], ""
    for w in words:
        test = f"{line} {w}".strip()
        if draw.textbbox((0, 0), test, font=font)[2] <= max_width:
            line = test
        else:
            lines.append(line)
            line = w
    if line:
        lines.append(line)
    return lines

def confidence_label(score):
    if score >= 0.8:
        return f"High ({int(score*100)}%)"
    elif score >= 0.6:
        return f"Moderate ({int(score*100)}%)"
    else:
        return f"Low ({int(score*100)}%)"

# ================= MAIN =================
def generate_report(img_path, predicted_class, confidence, file_name):
    report_path = None
    try:
        info = FRACTURE_INFO.get(predicted_class)
        if info is None:
            raise ValueError("Unknown fracture class")

        # Setup A4 Canvas (150 DPI)
        WIDTH, HEIGHT = 1240, 1754
        report = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
        draw = ImageDraw.Draw(report)

        title_f, section_f, body_f, small_f = load_fonts_a4()

        # Colors
        TITLE_COLOR = (20, 20, 20)
        SECTION_COLOR = (40, 40, 40)
        TEXT_COLOR = (30, 30, 30)
        MUTED_COLOR = (120, 120, 120)
        LINE_COLOR = (200, 200, 200)

        MARGIN_X = 80
        y = 80

        # ===== HEADER =====
        title = "FRACTURE ANALYSIS REPORT"
        draw.text((center_x(draw, title, title_f, WIDTH), y), title, fill=TITLE_COLOR, font=title_f)
        y += 70
        draw.line((MARGIN_X, y, WIDTH - MARGIN_X, y), fill=LINE_COLOR, width=2)
        y += 50

        # ===== IMAGE PLACEMENT (Right side) =====
        img = Image.open(img_path).convert("RGB")
        IMG_MAX_W, IMG_MAX_H = 450, 500
        img.thumbnail((IMG_MAX_W, IMG_MAX_H), Image.Resampling.LANCZOS)
        img_w, img_h = img.size

        img_x = WIDTH - MARGIN_X - img_w
        report.paste(img, (img_x, y))

        # ===== REPORT DETAILS (Left side) =====
        draw.text((MARGIN_X, y), "REPORT DETAILS", fill=SECTION_COLOR, font=section_f)
        y_details = y + 50
        
        date_str = datetime.now().strftime("%B %d, %Y")
        time_str = datetime.now().strftime("%I:%M %p")
        
        details = [
            ("Scan Type:", "Radiographic Image (X-Ray)"),
            ("Report Date:", f"{date_str} at {time_str}"),
            ("Patient ID:", "ANON-" + datetime.now().strftime("%y%m%d%H%M"))
        ]
        
        for label, val in details:
            draw.text((MARGIN_X, y_details), label, fill=MUTED_COLOR, font=body_f)
            draw.text((MARGIN_X + 160, y_details), val, fill=TEXT_COLOR, font=body_f)
            y_details += 40

        # Move y below both the image and the details section
        y = max(y + img_h, y_details) + 60
        draw.line((MARGIN_X, y, WIDTH - MARGIN_X, y), fill=LINE_COLOR, width=1)
        y += 50

        # Helper to print sections
        def print_section(heading, lines_list, current_y, bullet=False):
            draw.text((MARGIN_X, current_y), heading, fill=SECTION_COLOR, font=section_f)
            current_y += 45
            for text in lines_list:
                prefix = "• " if bullet else ""
                for line in wrap(draw, prefix + text, body_f, WIDTH - MARGIN_X * 2):
                    indent = 20 if bullet else 0
                    draw.text((MARGIN_X + indent, current_y), line, fill=TEXT_COLOR, font=body_f)
                    current_y += 35
                current_y += 10 # space between items/paragraphs
            return current_y + 30

        # ===== IMPRESSION =====
        impression = f"Findings suggest a {predicted_class.lower()}."
        y = print_section("Impression", [impression], y)

        # ===== DETAILED DESCRIPTION =====
        desc = info.get("description", "No description available.")
        y = print_section("Detailed Description", [desc], y)

        # ===== KEY FINDINGS =====
        y = print_section("Key Findings", info["findings"], y, bullet=True)

        # ===== CLINICAL ASSESSMENT =====
        assessment = [
            f"Severity: {info['severity']}"
        ]
        y = print_section("Clinical Assessment", assessment, y, bullet=True)

        # ===== RECOMMENDATIONS =====
        y = print_section("Recommendations", info["recommendations"], y, bullet=True)

        # ===== FOOTER =====
        footer_y = HEIGHT - 100
        draw.line((MARGIN_X, footer_y, WIDTH - MARGIN_X, footer_y), fill=LINE_COLOR, width=1)
        
        footer_text = "AI-assisted report. Clinical correlation required."
        draw.text((center_x(draw, footer_text, small_f, WIDTH), footer_y + 20),
                  footer_text, fill=MUTED_COLOR, font=small_f)

        # Save
        os.makedirs("static/reports/", exist_ok=True)
        base_name = os.path.splitext(file_name)[0]
        report_filename = f"report_{base_name}.pdf"
        report_path = os.path.join("static/reports/", report_filename)
        report.save(report_path, "PDF", resolution=100.0)

    except Exception as e:
        logging.error(f"Report generation error: {e}")
        report_path = None

    return report_path

@app.route('/prediction', methods=["GET", "POST"])
def prediction():
    if request.method == "POST":
        img = request.files["img"]
        file_name = img.filename
        img_path = os.path.join('static/saves_images/', file_name)
        img.save(img_path)

        predicted_class, confidence = make_prediction(img_path)

        report_path = generate_report(img_path, predicted_class, confidence, file_name)

        return jsonify({
            "predicted_class": predicted_class,
            "file_name": file_name,
            "report_file": os.path.basename(report_path) if report_path else None
        })

    return render_template('prediction.html')


if __name__ == '__main__':
    app.run(debug = True)