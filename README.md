# 🧠 Smart Traffic & Travel Time Prediction System
### *Deep Learning Final Year Project*

This project is a complete AI-driven solution for predicting urban traffic congestion levels and estimated travel times. It utilizes a **Multi-Layer Perceptron (MLP) Neural Network** trained on real-world urban traffic data.

---

## 🚀 Features
* **Traffic Classification:** Predicts "Low", "Medium", or "High" congestion using Deep Learning.
* **Travel Time Regression:** Estimates the exact travel time in minutes.
* **Modern Dashboard:** Built with Streamlit for a clean, user-friendly experience.
* **Technical Insights:** Displays the neural network architecture and live learning metrics.

---

## 📂 Project Structure
```text
Smart_Traffic_Project/
├── app.py                # Main Streamlit Dashboard
├── data/
│   └── urban_traffic_congestion_travel_time.csv  # Kaggle Dataset
├── models/
│   ├── traffic_classifier.pkl   # Trained Classification Brain
│   ├── time_regressor.pkl       # Trained Regression Brain
│   └── label_encoder.pkl        # Category Translator
├── src/
│   ├── data_preprocessing.py    # Scaling & Encoding logic
│   ├── train_model.py           # Deep Learning Training script
│   └── predict.py               # Live Inference logic
└── requirements.txt      # List of dependencies
🛠️ Technical Architecture
The system utilizes two separate Neural Networks (Multi-Layer Perceptrons) with the following specifications:

Hidden Layers: 3 Layers (128 ➔ 64 ➔ 32 neurons)

Activation Function: ReLU (Rectified Linear Unit)

Optimization: Adam Optimizer

Preprocessing: Standard Scaling for numeric features and One-Hot Encoding for categorical features.

Early Stopping: Implemented to prevent overfitting and ensure model convergence.

🏃 Setup & Execution Instructions
1. Create and Activate Virtual Environment
Bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
2. Install Dependencies
Bash
pip install -r requirements.txt
3. Train the Deep Learning Models
Watch the terminal for the epochs and loss values:

Bash
python src/train_model.py
4. Launch the Application
Bash
python -m streamlit run app.py
📊 Results & Performance
The model demonstrates intelligent pattern recognition across various city zones and weather conditions. By implementing Early Stopping, the model achieves an optimal balance between accuracy and generalization, ensuring it performs well on unseen real-world data.

Developed for University Final Year Submission


---

### **How to use this:**
1. Right-click in your VS Code folder list.
2. Select **New File** and name it `README.md`.
3. Paste the text above and save it.

Now, when you open the folder in VS Code, you can click the "Open Preview" button (the little page icon with a magnifying glass at the top right) to see how beautiful it looks!

**Would you like me to help you prepare the "Questions & Answers" for your final Viva/Defense now?**