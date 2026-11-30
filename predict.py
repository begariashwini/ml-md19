import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

#STEP-1: Load the saved model
def load_model(model_path="best_model.joblib"):
    model = joblib.load(model_path)
    return model

#STEP-2: Create a reusable prediction function
def make_prediction(model, input_data):
    prediction = model.predict(input_data)
    
    # Note: If the best model doesn't support predict_proba natively, 
    # we can fallback safely.
    try:
        probabilities = model.predict_proba(input_data)
        prob_malignant = probabilities[0][0]
        prob_benign = probabilities[0][1]
    except AttributeError:
        prob_malignant = 1.0 if prediction[0] == 0 else 0.0
        prob_benign = 1.0 if prediction[0] == 1 else 0.0
        
    result = "Malignant" if prediction[0] == 0 else "Benign"
    return {
        "prediction": result,
        "probabilities": {
            "malignant": prob_malignant,
            "benign": prob_benign
        }
    }

#STEP-3: Run a sample prediction when executed directly
if __name__ == "__main__":
    model = load_model()
    data = load_breast_cancer()
    feature_names = data.feature_names
    
    # Initialize sample input dictionary with zeros
    sample_input = {name: 0.0 for name in feature_names}
    sample_input["mean radius"] = 15.0
    sample_input["mean texture"] = 18.0
    sample_input["mean perimeter"] = 100.0
    
    input_df = pd.DataFrame(
        [sample_input],
        columns=feature_names
    )
    
    output = make_prediction(model, input_df)
    print("Model loaded successfully!")
    print("\nPrediction:", output["prediction"])
    print("\nPrediction Probabilities:")
    print("Malignant:", output["probabilities"]["malignant"])
    print("Benign:", output["probabilities"]["benign"])
