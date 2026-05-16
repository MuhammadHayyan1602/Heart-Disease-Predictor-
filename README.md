❤️ Heart Disease Risk Predictor (Machine Learning Project)
This project is a Machine Learning application that predicts whether a person has a risk of heart disease based on medical attributes. It is built using Python and Scikit-learn and uses a Logistic Regression model trained on a Kaggle dataset.
The system takes patient health data as input and predicts:

0 → No Heart Disease ❤️
1 → Heart Disease Risk ⚠

📌 Features
🏥 Predict heart disease risk using medical inputs
📊 Shows prediction result (0 or 1)
⚡ Uses Machine Learning (Logistic Regression)
🧪 Trained on real Kaggle dataset
📈 Data preprocessing with StandardScaler
🖥 Simple Python-based implementation

🧰 Technologies Used
Python 🐍
Pandas
Scikit-learn
NumPy
Matplotlib (optional for visualization)

📂 Dataset
Source: Kaggle Heart Disease Dataset
File: heart.csv
Shape: 1025 rows × 14 columns

🧬 Features (Input Variables)
Feature	Description
age	Age of patient
sex	Gender (1 = Male, 0 = Female)
cp	Chest pain type
trestbps	Resting blood pressure
chol	Cholesterol level
fbs	Fasting blood sugar
restecg	ECG results
thalach	Maximum heart rate
exang	Exercise induced angina
oldpeak	ST depression
slope	Slope of peak exercise
ca	Number of vessels
thal	Thalassemia type

🎯 Output
0 → No Heart Disease ❤️
1 → Heart Disease Risk ⚠

⚙️ Machine Learning Model
Algorithm: Logistic Regression
Train/Test Split: 80% / 20%
Feature Scaling: StandardScaler
Evaluation:
Accuracy Score
Classification Report (Precision, Recall, F1-score)

🧠 How It Works
Load dataset (heart.csv)
Separate features (X) and target (y)
Split data into training and testing sets
Scale features using StandardScaler
Train Logistic Regression model
Predict results on test data
User inputs patient data → model predicts risk

📊 Model Performance
The model achieves approximately:
~79% accuracy

💻 How to Run Project
1. Install requirements
pip install pandas scikit-learn matplotlib
2. Run Python file
python app.py

🧪 Sample Prediction
Example patient input:
Age: 63  
Sex: 1  
Chest Pain: 3  
BP: 145  
Cholesterol: 233  
...

Output:
⚠ High Risk of Heart Disease

📌 Future Improvements
Improve accuracy using Random Forest or XGBoost
Add Streamlit web UI (optional future step)
Add graphical dashboard
Add patient history tracking

👨‍💻 Author
Name: Muhammad Hayyan 
Role: AI / ML Student Developer

📜 License
This project is for educational purposes only.

🚀 One-line Summary
A machine learning project that predicts heart disease risk using patient medical data with Logistic Regression.
