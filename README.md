# Bone Fracture Classification in X-Rays Using Deep Learning

This project aims to enhance bone fracture classification through deep learning models. It is divided into two primary directories: `FRONT END` (the user-facing application) and `BACKEND` (the machine learning pipeline and models).



## 🖥️ FRONT END

The frontend is a Flask-based web application providing a user interface to upload X-ray images, run inferences, and generate clinical PDF reports.

### Structure Details
- **`app.py`**: The core Flask backend for the frontend instance. 
  - **Routes**: `/`, `/about`, `/register`, `/login`, `/home`, `/prediction`.
  - **Machine Learning Integration**: Loads a VGG19 feature extractor + Random Forest classifier model (`vgg19_random_forest.joblib` and `vgg19_scaler.joblib`) for predicting 10 different types of fractures.
  - **Report Generation**: Implements a `generate_report` function utilizing `PIL` to create beautifully formatted PDF reports populated with dynamic fracture descriptions and recommendations.
  - **Database Integration**: Connects to a local MySQL DB for user authentication (Login/Registration).
- **`requirements.txt` / `requirements_mac.txt`**: Project dependencies (Flask, TensorFlow, scikit-learn, PIL, MySQL connector).
- **`db.sql`**: Contains the SQL schema setups for user management.
- **`static/`**: Holds static assets for the application.
  - `css/`, `fonts/`, `images/`, `js/`: Web styling & interactive scripts.
  - `reports/`: Temporarily stores generated PDF reports.
  - `saves_images/`: Directory to store the user-uploaded X-Ray images.
- **`templates/`**: HTML views used by `app.py`.
  - Includes `index.html`, `login.html`, `register.html`, `home.html`, `about.html`, and `prediction.html`.

---

## 🧠 BACKEND

The backend acts as the machine learning laboratory and model repository. It contains the raw/processed datasets, training notebooks, and diverse trained weights.

### Structure Details
- **Jupyter Notebooks (`*.ipynb`)**:
  - `bone-fracture.ipynb`, `code.ipynb`, `modify.ipynb`: These contain the exploratory data analyses (EDA), data preprocessing, feature extraction procedures, and the training code for various models.
- **`Bone Break Classification/` (Dataset)**:
  - This folder contains the X-Ray image dataset split into 10 respective fracture directories (e.g., *Avulsion fracture*, *Comminuted fracture*, *Hairline Fracture*, etc.).
- **Trained Models & Scalers**:
  - Contains `.joblib` and `.pt` formats of trained feature extractors, scalers, and final classifiers.
  - Evaluated architectures include: **VGG19**, **DenseNet**, **EfficientNet**, **MobileNet**, and **YOLO11x**.
  - Final classifiers include combinations with **SVM**, **Random Forest**, and **XGBoost**.
- **`saved_models/`**:
  - Seems to archive the highest performing "champion" models isolated from the rest (e.g., `BoneBreak_YOLOv11x_XGBoost_CHAMPION.joblib`).

---

## 🚀 How to Run

1. **Database Setup**: Run `db.sql` on your local MySQL server.
2. **Environment**: Install packages via `pip install -r FRONT END/requirements.txt`.
3. **Execution**: Navigate into `FRONT END/` and run `python app.py`. The Flask server should bind to local host (usually port `5000` or `8000`).
