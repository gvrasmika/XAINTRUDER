import pandas as pd
import torch
import numpy as np
import json
from flask import Flask, request, render_template
from model import TCN 
from captum.attr import IntegratedGradients 

app = Flask(__name__)

MODEL_PATH = 'tcn_ids_model_98acc.pth'
INPUT_FEATURES = 9
SEQ_LEN = 10
DEVICE = torch.device('cpu')

FEATURE_NAMES = [
    'Init_Win_bytes_fwd', 'Total Len Fwd Pkts', 'Init_Win_bytes_bwd',
    'Subflow Fwd Bytes', 'Total Fwd Pkts', 'Pkt Len Std',
    'Pkt Len Var', 'Bwd Header Len', 'Fwd Header Len'
]

print("Loading TCN Model...")
model = TCN(num_inputs=INPUT_FEATURES, num_channels=[32, 64, 128], kernel_size=3, dropout=0.2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

def preprocess_csv(file):
    """Same preprocessing as before"""
    df = pd.read_csv(file)
    expected_cols = [
        'Init_Win_bytes_forward', 'Total Length of Fwd Packets', 'Init_Win_bytes_backward',
        'Subflow Fwd Bytes', 'Total Fwd Packets', 'Packet Length Std',
        'Packet Length Variance', 'Bwd Header Length', 'Fwd Header Length'
    ]
    df = df[expected_cols]
    data = df.values
    if len(data) < SEQ_LEN:
        pad = np.zeros((SEQ_LEN - len(data), INPUT_FEATURES))
        data = np.vstack((data, pad))
    else:
        data = data[:SEQ_LEN, :]
    tensor = torch.FloatTensor(data).unsqueeze(0) 
    return tensor

def explain_prediction(input_tensor):
    """
    Uses Integrated Gradients to find which features caused the attack detection.
    """
    ig = IntegratedGradients(model)
    
    # target=1 means "Explain why this is class 1 (Attack)"
    attributions = ig.attribute(input_tensor, target=1, n_steps=50)
    
    # attributions shape: (1, 10, 9) -> (Batch, Seq, Features)
    # We sum over the sequence (dim=1) to get importance per feature
    # Result shape: (9,)
    attr_sum = attributions.sum(dim=1).squeeze(0).detach().numpy()
    
    # Normalize simply for visualization (percentage contribution)
    attr_sum = attr_sum / np.linalg.norm(attr_sum, ord=1) 
    
    return attr_sum.tolist()

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    confidence = ""
    status_class = ""
    xai_data = None
    xai_labels = json.dumps(FEATURE_NAMES) # Pass labels to JS

    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', prediction="No file uploaded")
        
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', prediction="No file selected")

        try:
            input_tensor = preprocess_csv(file)
            input_tensor = input_tensor.to(DEVICE)
            
            # 1. Enable Gradient Calculation for XAI (Important!)
            input_tensor.requires_grad_()

            # 2. Inference
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)
            pred_idx = torch.argmax(probs, dim=1).item()
            conf_score = probs[0][pred_idx].item() * 100

            # 3. Result Logic
            if pred_idx == 1:
                prediction_text = " ATTACK DETECTED"
                status_class = "danger"
                
                # --- RUN XAI ONLY IF ATTACK DETECTED ---
                print("Calculating explanations...")
                importance_scores = explain_prediction(input_tensor)
                xai_data = json.dumps(importance_scores) # Send scores to frontend
                
            else:
                prediction_text = "TRAFFIC BENIGN"
                status_class = "success"
                
            confidence = f"Confidence: {conf_score:.2f}%"

        except Exception as e:
            print(e)
            prediction_text = f"Error: {str(e)}"
            status_class = "error"

    return render_template('index.html', 
                           prediction=prediction_text, 
                           confidence=confidence,
                           status_class=status_class,
                           xai_data=xai_data,
                           xai_labels=xai_labels)

if __name__ == '__main__':
    app.run(debug=True, port=5000)