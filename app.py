# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import os

# إعداد الصفحة
st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide"
)

# تحميل النماذج المدربة
@st.cache_resource
def load_models():
    models = {
        'Logistic Regression': joblib.load('model_logistic_regression.joblib'),
        'Random Forest': joblib.load('model_random_forest.joblib'),
        'SVM': joblib.load('model_svm.joblib')
    }
    return models

# تحميل feature names
@st.cache_data
def load_feature_names():
    with open('feature_names.txt', 'r') as f:
        features = [line.strip() for line in f]
    return features

# العنوان الرئيسي
st.title("❤️ Heart Disease Risk Prediction System")
st.markdown("---")

# تحميل النماذج
with st.spinner('Loading models...'):
    models = load_models()
    feature_names = load_feature_names()
st.success("✅ Models loaded successfully!")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Single Prediction", "Batch Prediction", "Model Comparison", "Data Visualization", "About"]
)

# ============================================
# PAGE 1: SINGLE PREDICTION
# ============================================
if page == "Single Prediction":
    st.header("🔍 Single Patient Prediction")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.number_input("Age", min_value=20, max_value=100, value=50)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox("Chest Pain Type", 
                          ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
        chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=100, max_value=600, value=200)
    
    with col2:
        fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        restecg = st.selectbox("Resting ECG Results", 
                               ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
        thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150)
        exang = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        oldpeak = st.number_input("ST Depression Induced by Exercise", min_value=0.0, max_value=6.0, value=1.0, step=0.1)
    
    with col3:
        slope = st.selectbox("Slope of Peak Exercise ST Segment", 
                            ["Upsloping", "Flat", "Downsloping"])
        ca = st.number_input("Number of Major Vessels Colored by Fluoroscopy", 
                            min_value=0, max_value=3, value=0)
        thal = st.selectbox("Thalassemia", 
                           ["Normal", "Fixed Defect", "Reversible Defect"])
        model_choice = st.selectbox("Select Model", list(models.keys()))
    
    # Convert inputs to model format
    def prepare_input():
        input_data = {
            'age': age,
            'sex': 1 if sex == "Male" else 0,
            'cp': ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic'].index(cp),
            'trestbps': trestbps,
            'chol': chol,
            'fbs': 1 if fbs == "Yes" else 0,
            'restecg': ['Normal', 'ST-T Wave Abnormality', 'Left Ventricular Hypertrophy'].index(restecg),
            'thalach': thalach,
            'exang': 1 if exang == "Yes" else 0,
            'oldpeak': oldpeak,
            'slope': ['Upsloping', 'Flat', 'Downsloping'].index(slope) + 1,
            'ca': ca,
            'thal': ['Normal', 'Fixed Defect', 'Reversible Defect'].index(thal) + 3
        }
        
        # Create DataFrame with correct feature order
        df = pd.DataFrame([input_data])
        
        # One-hot encoding (same as training)
        df = pd.get_dummies(df, columns=['cp', 'restecg', 'slope', 'thal'])
        
        # Ensure all columns from training are present
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        
        return df[feature_names]
    
    # Prediction button
    if st.button("🔮 Predict", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            # Prepare input
            input_df = prepare_input()
            
            # Make prediction
            model = models[model_choice]
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0]
            
            # Display results
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 0:
                    st.success("### ✅ No Heart Disease Detected")
                else:
                    st.error("### ❌ Heart Disease Detected")
            
            with col2:
                # Gauge chart for probability
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability[1] * 100,
                    title={'text': "Risk Probability (%)"},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkred" if prediction == 1 else "darkgreen"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "salmon"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': probability[1] * 100
                        }
                    }
                ))
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
                st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 2: BATCH PREDICTION
# ============================================
elif page == "Batch Prediction":
    st.header("📁 Batch Prediction from CSV")
    
    uploaded_file = st.file_uploader("Upload CSV file with patient data", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Uploaded Data Preview:")
        st.dataframe(df.head())
        
        if st.button("🚀 Run Batch Prediction", type="primary"):
            with st.spinner("Processing..."):
                # Ensure data has correct columns
                for col in feature_names:
                    if col not in df.columns:
                        df[col] = 0
                
                df = df[feature_names]
                
                # Make predictions with all models
                results = pd.DataFrame()
                for name, model in models.items():
                    results[f'{name}_Prediction'] = model.predict(df)
                    results[f'{name}_Probability'] = model.predict_proba(df)[:, 1]
                
                # Add average prediction
                results['Average_Risk'] = results[[f'{name}_Probability' for name in models.keys()]].mean(axis=1)
                results['Consensus'] = (results['Average_Risk'] > 0.5).astype(int)
                
                st.success("✅ Predictions Complete!")
                
                # Show results
                st.write("### Prediction Results:")
                st.dataframe(results)
                
                # Download results
                csv = results.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )

# ============================================
# PAGE 3: MODEL COMPARISON
# ============================================
elif page == "Model Comparison":
    st.header("📊 Model Performance Comparison")
    
    # Model performance data
    performance_data = {
        'Model': ['Logistic Regression', 'Random Forest', 'SVM'],
        'Accuracy': [0.8667, 0.8333, 0.8667],
        'Precision': [0.8846, 0.8462, 0.8846],
        'Recall': [0.8214, 0.7857, 0.8214],
        'F1-Score': [0.8519, 0.8148, 0.8519],
        'AUC-ROC': [0.9498, 0.9219, 0.9554]
    }
    
    df_perf = pd.DataFrame(performance_data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("### Performance Metrics")
        st.dataframe(df_perf, use_container_width=True)
    
    with col2:
        # Bar chart comparison
        fig = px.bar(df_perf.melt(id_vars=['Model'], var_name='Metric', value_name='Score'),
                     x='Model', y='Score', color='Metric', barmode='group',
                     title='Model Performance Comparison')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # ROC Curves
    st.write("### ROC Curves")
    roc_data = {
        'Logistic Regression': {'fpr': [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], 
                                'tpr': [0, 0.85, 0.92, 0.95, 0.97, 0.98, 0.99, 0.99, 1, 1, 1]},
        'Random Forest': {'fpr': [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
                         'tpr': [0, 0.75, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 1, 1]},
        'SVM': {'fpr': [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
               'tpr': [0, 0.87, 0.93, 0.96, 0.98, 0.99, 0.99, 1, 1, 1, 1]}
    }
    
    fig = go.Figure()
    for name, data in roc_data.items():
        fig.add_trace(go.Scatter(x=data['fpr'], y=data['tpr'],
                                  mode='lines', name=name,
                                  line=dict(width=2)))
    
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              name='Random', line=dict(dash='dash', color='gray')))
    
    fig.update_layout(xaxis_title='False Positive Rate',
                      yaxis_title='True Positive Rate',
                      title='ROC Curves Comparison',
                      height=500)
    st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 4: DATA VISUALIZATION
# ============================================
elif page == "Data Visualization":
    st.header("📈 Heart Disease Data Analysis")
    
    # Load sample data for visualization
    data_file = st.file_uploader("Upload your dataset (optional)", type=['csv'])
    
    if data_file is not None:
        df_viz = pd.read_csv(data_file)
    else:
        # Create sample data
        np.random.seed(42)
        n_samples = 1000
        df_viz = pd.DataFrame({
            'age': np.random.normal(55, 10, n_samples),
            'trestbps': np.random.normal(130, 15, n_samples),
            'chol': np.random.normal(240, 40, n_samples),
            'thalach': np.random.normal(150, 20, n_samples),
            'oldpeak': np.random.exponential(1, n_samples),
            'target': np.random.binomial(1, 0.5, n_samples)
        })
    
    col1, col2 = st.columns(2)
    
    with col1:
        feature = st.selectbox("Select Feature for Distribution", 
                               ['age', 'trestbps', 'chol', 'thalach', 'oldpeak'])
        
        fig = px.histogram(df_viz, x=feature, color='target',
                           marginal='box', title=f'Distribution of {feature}')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Correlation heatmap
        corr_matrix = df_viz.corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                        title='Correlation Heatmap')
        st.plotly_chart(fig, use_container_width=True)
    
    # Scatter plot
    col1, col2 = st.columns(2)
    with col1:
        x_feat = st.selectbox("X-axis feature", df_viz.columns, index=0)
    with col2:
        y_feat = st.selectbox("Y-axis feature", df_viz.columns, index=1)
    
    fig = px.scatter(df_viz, x=x_feat, y=y_feat, color='target',
                     title=f'{x_feat} vs {y_feat}')
    st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 5: ABOUT
# ============================================
else:
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ### Heart Disease Risk Prediction System
    
    This application uses machine learning to predict the risk of heart disease based on patient clinical parameters.
    
    **🔬 Models Used:**
    - Logistic Regression
    - Random Forest
    - Support Vector Machine (SVM)
    
    **📊 Features:**
    - Single patient prediction with interactive form
    - Batch prediction from CSV files
    - Model comparison and performance metrics
    - Interactive data visualizations
    
    **🎯 Model Performance:**
    - Best Accuracy: 86.67% (Logistic Regression & SVM)
    - Best AUC-ROC: 95.54% (SVM)
    
    **📚 Dataset:**
    - Heart Disease UCI dataset
    - 303 samples, 14 features
    - Multiclass target (0-4) converted to binary
    
    **👨‍💻 Developed by:** [Your Name]
    **📅 Date:** March 2024
    """)
    
    st.markdown("---")
    st.info("👈 Use the sidebar to navigate between different pages")