#GenoGuardAI  

import pandas as pd
import numpy as np
import gradio as gr

from sklearn.preprocessing import StandardScaler


from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier

import shap
import joblib

df=pd.read_csv('genetic_disease_dataset.csv')

cat_model = joblib.load("cat_model.pkl")
rf = joblib.load("rf.pkl")
xgb_model = joblib.load("xgb_model.pkl")
ensemble=joblib.load("ensemble.pkl")
final_model=joblib.load("final_model.pkl")

disease_map = {
    0: 'Thalassemia',
    1: 'Hemophilia',
    2: 'Breast Cancer',
    3: 'Sickle Cell Anemia',
    4: 'Cystic Fibrosis'
}

# Text სვეტის შექმნა
df['Disease_name'] = df['Disease'].map(disease_map)

target_col = 'Disease'

print(f"\nTarget column: '{target_col}'")
print("unique labels:", sorted(df[target_col].unique()))

# მომზადება
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

X = df.drop(["Disease", "Disease_name"], axis=1)
feature_cols = X.columns.tolist()
scaler = StandardScaler()
scaler.fit(X)

gender_map_labels = {0: 'Male', 1: 'Female'}
family_history_map_labels = {0: 'No', 1: 'Yes'}
p53_mutation_map_labels = {0: 'Normal', 1: 'Mutated'}

feature_meta = {
    "Age": "10–70 years",
    "Gender": "Male / Female",
    "Family_History": "Yes / No",
    "Hemoglobin": "g/dL",
    "Fetal_Hemoglobin": "% (high in Thalassemia / Sickle Cell)",
    "RDW_CV": "% ",
    "Serum_Ferritin": "ng/mL",
    "BRCA1_Expression": "0.0 – 1.0",
    "p53_Mutation": "Normal / Mutated",
    "Sweat_Chloride": "mmol/L",
    "Sickled_RBC_Percent": "%",
    "IL6_Level": "pg/mL"
}

def validate_inputs(data):
    errors = []

    if not (10 <= data["Age"] <= 70):
        errors.append("Age must be between 10 and 70")

    if data["Hemoglobin"] < 0:
        errors.append("Hemoglobin must be positive")

    if not (0 <= data["Fetal_Hemoglobin"] <= 100):
        errors.append("Fetal Hemoglobin must be 0–100%")

    if data["RDW_CV"] < 0:
        errors.append("RDW_CV must be ≥ 0")

    if data["Serum_Ferritin"] < 0:
        errors.append("Serum Ferritin must be ≥ 0")

    if not (0 <= data["BRCA1_Expression"] <= 1):
        errors.append("BRCA1 Expression must be between 0 and 1")

    if data["Sweat_Chloride"] < 0:
        errors.append("Sweat Chloride must be ≥ 0")

    if not (0 <= data["Sickled_RBC_Percent"] <= 100):
        errors.append("Sickled RBC Percent must be 0–100%")

    if data["IL6_Level"] < 0:
        errors.append("IL6 Level must be ≥ 0")

    return errors

def encode_inputs(data):
    encoded = data.copy()

    encoded["Gender"] = 0 if data["Gender"] == "Male" else 1
    encoded["Family_History"] = 0 if data["Family_History"] == "No" else 1
    encoded["p53_Mutation"] = 0 if data["p53_Mutation"] == "Normal" else 1

    return encoded

def predict_disease(model_choice, *feature_values):
    try:

        raw_input_data = {}
        input_feature_values = feature_values

        for col, val in zip(feature_cols, input_feature_values):
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return "Error: Please fill in all fields.!", ""
            raw_input_data[col] = val

        # Encode categorical features
        encoded_input_data = encode_inputs(raw_input_data)

        # Validate numerical data
        validation_errors = validate_inputs(encoded_input_data)
        if validation_errors:
            return "input errors:\n" + "\n".join(validation_errors), ""

        input_df = pd.DataFrame([encoded_input_data])

        input_processed = pd.DataFrame(columns=X.columns)
        for col in X.columns:
            if col in input_df.columns:
                input_processed[col] = input_df[col]
            else:
                input_processed[col] = 0

        input_processed = input_processed[X.columns]

        input_scaled = scaler.transform(input_processed)

        model = None
        shap_model = None
        if model_choice == "Random Forest":
            model = rf
            shap_model = rf
        elif model_choice == "CatBoost":
            model = cat_model
            shap_model = cat_model
        elif model_choice == "XGBoost":
            model = xgb_model
            shap_model = xgb_model
        elif model_choice == "Ensemble":
            model = ensemble
            shap_model = rf # Using Random Forest for SHAP explanation
        elif model_choice == "Best Model(Auto-selected)":
            model = final_model
            shap_model = final_model
        else:
            return "Error: Unknown model selection", ""

        probs = model.predict_proba(input_scaled)[0]

        results = {disease_map.get(i, f"class {i}"): f"{p*100:.2f}%" for i, p in enumerate(probs)}
        pred_class = np.argmax(probs)
        pred_disease = disease_map.get(pred_class, "unknown")

        output = f"**Prediction: {pred_disease}**\n\nRisks:\n"
        for d, p in sorted(results.items(), key=lambda x: x[1], reverse=True):
            output += f"• {d}: {p}\n"


        explainer = shap.TreeExplainer(shap_model)
        shap_values_full = explainer.shap_values(input_scaled)

        # Determine the correct SHAP values for the predicted class
        if isinstance(shap_values_full, list):

            shap_values_for_predicted_class = shap_values_full[pred_class][0]
        elif isinstance(shap_values_full, np.ndarray) and shap_values_full.ndim == 3:

            shap_values_for_predicted_class = shap_values_full[0, :, pred_class]
        else:

            if shap_values_full.ndim == 2 and shap_values_full.shape[0] == 1:
                shap_values_for_predicted_class = shap_values_full[0]
            else:
                raise ValueError(f"Unexpected SHAP values format: {type(shap_values_full)}, shape: {getattr(shap_values_full, 'shape', 'N/A')}")


        feature_importance = pd.Series(np.abs(shap_values_for_predicted_class), index=X.columns)
        top_features = feature_importance.nlargest(3)

        combined_feature_output = ""
        for feature, importance in top_features.items():
            original_value = raw_input_data[feature]
            combined_feature_output += f"• {feature} (value: {original_value}): {importance:.2f}\n"

        return output, combined_feature_output

    except Exception as e:
        return f"Error: {str(e)}\nPlease check the data entered.", ""

# Gradio interface
inputs = [
    gr.Dropdown(choices=["Random Forest", "CatBoost", "XGBoost","Ensemble","Best Model(Auto-selected)"], label="Model", value="Random Forest")
]

for col in feature_cols:
    label = col.replace('_', ' ').title()
    description = feature_meta.get(col, '')

    if col == 'Gender':
        inputs.append(gr.Dropdown(choices=list(gender_map_labels.values()), label=label, value='Male', info=description))
    elif col == 'Family_History':
        inputs.append(gr.Dropdown(choices=list(family_history_map_labels.values()), label=label, value='No', info=description))
    elif col == 'p53_Mutation':
        inputs.append(gr.Dropdown(choices=list(p53_mutation_map_labels.values()), label=label, value='Normal', info=description))
    else:
        unique = df[col].dropna().unique()
        if len(unique) <= 20 or df[col].dtype == 'object':
            choices = [str(x) for x in sorted(unique)]
            inputs.append(gr.Dropdown(choices=choices, label=label, value=choices[0] if choices else None, info=description))
        else:
            inputs.append(gr.Number(label=label, value=0, info=description))

outputs = [
    gr.Textbox(label="Prediction and Risks (%)"),
    gr.Textbox(label="Most Influential Features(SHAP)")
]

gr.Interface(
    fn=predict_disease,
    inputs=inputs,
    outputs=outputs,
    title="Genetic disease risk prediction",
    description="Select a model and fill in all the fields."
).launch()