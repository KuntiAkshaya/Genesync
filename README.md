Genetic Disease Risk Prediction Web App
This Gradio web application predicts the risk of five genetic diseases using machine learning models: Random Forest, CatBoost, XGBoost, and an Ensemble model. It also provides feature importance analysis using SHAP values to explain predictions.

Made by Georgian Students
Lizi Robakidze
Giorgi Rukhaia
Supported Diseases
Thalassemia
Hemophilia
Breast Cancer
Sickle Cell Anemia
Cystic Fibrosis
How to Use
Select a model from the dropdown menu.
Fill in all patient features: Age, Gender, Family History, Hemoglobin, Fetal Hemoglobin, RDW CV, Serum Ferritin, BRCA1 Expression, p53 Mutation, Sweat Chloride, Sickled RBC Percent, IL6 Level.
Click Submit.
The app will display:
Predicted disease and risk probabilities (%)
Top 3 most influential features affecting the prediction (based on SHAP values).
Features
Multi-model prediction (Random Forest, CatBoost, XGBoost, Ensemble, Auto-selected best model)
Input validation for numeric and categorical features
SHAP-based feature importance for model interpretability
Responsive Gradio interface
Notes
This application is for educational and research purposes only. It is not a substitute for professional medical advice.
Model performance may vary depending on input data quality.
Technical Details
Programming language: Python 3.13
Libraries: pandas, numpy, scikit-learn, XGBoost, CatBoost, Gradio, SHAP, Optuna, Matplotlib, Seaborn
Models are pre-trained on a dataset of patient genetic features.
Predictions are probabilities per disease class.