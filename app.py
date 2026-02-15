import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from google import genai
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os
from datetime import datetime
from dotenv import load_dotenv

# --- INITIALIZE ENVIRONMENT ---
load_dotenv()
st.set_page_config(page_title="SĀVI-Alco: Intelligence Hub", layout="wide", page_icon="🍾")
# 2. DEFINE the function first
def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key: return key
    try:
        if "GEMINI_API_KEY" in st.secrets: return st.secrets["GEMINI_API_KEY"]
    except: pass
    return None
# --- PROFESSIONAL REPORT GENERATOR (Local + AI) ---
def get_professional_report(key, model_name, acc, cm, features, imp_data=None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 1. Attempt AI Analysis
    ai_insight = ""
    if key:
        try:
            client = genai.Client(api_key=key)
            prompt = f"Perform a senior clinical audit on a {model_name} model with {acc:.2f}% accuracy predicting WHO alcohol risks. Features: {features}."
            response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            ai_insight = response.text
        except Exception:
            ai_insight = "Note: AI Cloud Analysis unavailable. Reverting to Local Statistical Audit."

    # 2. Build the Professional Document Structure
    # Breaking down the Confusion Matrix for the report
    tn, fp, fn, tp = cm.ravel()
    
    report_template = f"""
==========================================================
SĀVI-ALCO: PROFESSIONAL MODEL VALIDATION AUDIT
==========================================================
TIMESTAMP: {timestamp}
MODEL ARCHITECTURE: {os.name}
PRIMARY METRIC (ACCURACY): {acc*100:.2f}%
----------------------------------------------------------

1. EXECUTIVE SUMMARY
The {os.name} algorithm was deployed to classify global alcohol 
consumption risks (Threshold: 7L per capita). The model 
demonstrated a predictive accuracy of {acc*100:.2f}%.

2. STATISTICAL PERFORMANCE (CONFUSION MATRIX)
- True Negatives (Low Risk correctly identified): {tn}
- True Positives (High Risk correctly identified): {tp}
- False Positives (Type I Error): {fp}
- False Negatives (Type II Error): {fn}

3. FEATURE HIERARCHY
The model processed the following vectors: {', '.join(features)}
{f"Top Feature Influence: {imp_data}" if imp_data else ""}

4. INTELLIGENCE INSIGHTS (AI GENERATED)
{ai_insight if ai_insight else "Statistical data indicates stable convergence."}

5. CONCLUSION & RECOMMENDATION
Based on a {acc*100:.2f}% accuracy, this model is classified as 
{'CLINICALLY STABLE' if acc > 0.85 else 'REQUIRING FURTHER CALIBRATION'}.

----------------------------------------------------------
DOCUMENT AUTHENTICATED BY SĀVI INTELLIGENCE ENGINE
==========================================================
"""
    return report_template

# --- (DATA LOADING & UI CONFIG AS PER YOUR PREVIOUS SCRIPT) ---
@st.cache_data
def load_who_data():
    df = pd.read_csv("who_alcohol_total_per_capita_2000_2022_clean.csv")
    df['Target'] = (df['alcohol_liters_per_capita'] > 7).astype(int)
    df['Level'] = pd.cut(df['alcohol_liters_per_capita'], bins=[0, 2, 5, 10, 25], labels=['Low', 'Moderate', 'High', 'Extreme'])
    return df

df = load_who_data()
api_key = os.getenv("GEMINI_API_KEY")

# --- SIDEBAR & NAVIGATION ---
# --- SIDEBAR & NAVIGATION ---
# 1. Branding
if os.path.exists("logo.png"):
    st.sidebar.image("logo.png", use_container_width=True)
else:
    st.sidebar.title("🍾 SĀVI-Analysis")

# 2. Intelligence Activation (One-time call)
api_key = get_api_key()
if api_key:
    st.sidebar.success("✅ Intelligence Active")
else:
    # Use a unique key for the manual input to avoid conflicts
    api_key = st.sidebar.text_input("Gemini API Key", type="password", key="manual_api_key")

st.sidebar.markdown("---")

# 3. Navigation
steps = [
    "1. Data Ingestion", "2. Global Heatmap", "3. Distribution Funnel", 
    "4. Global Bottle Comparisons", "5. Sunburst Hierarchy", 
    "6. Country Comparison", "7. 3D PCA Space", 
    "8. Extreme Insights", "9. Predictive Hub"
]
choice = st.sidebar.radio("Navigation", steps)

# --- ROUTING (Steps 1-8 remain as you have them) ---
if choice == "1. Data Ingestion":
    st.header("Step 1: Dataset Profiling")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Nations", df['country'].nunique())
    c3.metric("Avg Consumption", f"{df['alcohol_liters_per_capita'].mean():.2f} L")
    st.dataframe(df.head(100), use_container_width=True)

elif choice == "2. Global Heatmap":
    st.header("Step 2: Spatiotemporal Map")
    fig_map = px.choropleth(df, locations="iso3", color="alcohol_liters_per_capita", 
                            hover_name="country", animation_frame="year", color_continuous_scale='YlOrRd')
    st.plotly_chart(fig_map, use_container_width=True)

elif choice == "3. Distribution Funnel":
    st.header("Step 3: Consumption Funnel")
    funnel_data = df['Level'].value_counts().reset_index()
    funnel_data.columns = ['Level', 'Count']
    st.plotly_chart(px.funnel(funnel_data, x='Count', y='Level', template="plotly_dark"), use_container_width=True)

elif choice == "4. Global Bottle Comparisons":
    st.header("Step 4: Bottle View Scatter")
    fig_bottle = px.scatter(df.sample(min(500, len(df))), x='year', y='alcohol_liters_per_capita',
                            color='alcohol_liters_per_capita', size='ci_width', hover_name='country',
                            color_continuous_scale='Viridis', template="plotly_dark")
    st.plotly_chart(fig_bottle, use_container_width=True)

elif choice == "5. Sunburst Hierarchy":
    st.header("Step 5: Hierarchical Breakdown")
    fig_sun = px.sunburst(df.sample(min(300, len(df))), path=['Level', 'country'], values='alcohol_liters_per_capita', color_continuous_scale='RdBu')
    st.plotly_chart(fig_sun, use_container_width=True)

elif choice == "6. Country Comparison":
    st.header("Step 6: Dual-Trend Analysis")
    countries = sorted(df['country'].unique())
    c1, c2 = st.columns(2)
    country_a = c1.selectbox("Country A", countries, index=0)
    country_b = c2.selectbox("Country B", countries, index=1)
    st.plotly_chart(px.line(df[df['country'].isin([country_a, country_b])], x='year', y='alcohol_liters_per_capita', color='country', markers=True), use_container_width=True)

elif choice == "7. 3D PCA Space":
    st.header("Step 7: Latent Feature Clustering")
    df_pca = df.dropna(subset=['alcohol_liters_per_capita', 'year', 'ci_width'])
    x_pca = StandardScaler().fit_transform(df_pca[['alcohol_liters_per_capita', 'year', 'ci_width']])
    components = PCA(n_components=3).fit_transform(x_pca)
    st.plotly_chart(px.scatter_3d(components, x=0, y=1, z=2, color=df_pca['alcohol_liters_per_capita'], template="plotly_dark"), use_container_width=True)

elif choice == "8. Extreme Insights":
    st.header("Step 8: Global Extremes Assessment")
    year = st.slider("Year", 2000, 2022, 2022)
    y_data = df[df['year'] == year]
    t10, b10 = y_data.nlargest(10, 'alcohol_liters_per_capita'), y_data.nsmallest(10, 'alcohol_liters_per_capita')
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(t10, x='alcohol_liters_per_capita', y='country', orientation='h', color_continuous_scale='Reds'), use_container_width=True)
    c2.plotly_chart(px.bar(b10, x='alcohol_liters_per_capita', y='country', orientation='h', color_continuous_scale='Tealgrn'), use_container_width=True)

# --- STEP 9: THE ADVANCED PREDICTIVE HUB ---
elif choice == "9. Predictive Hub":
    st.header("🔮 Model Intelligence Command Center")
    st.write("Auditing predictive capabilities to classify Global Health Risks (>7L Threshold).")
    
    # --- 1. ML DATA ENGINE ---
    le = LabelEncoder()
    df_ml = df.copy().dropna(subset=['country', 'year', 'Target'])
    df_ml['country_enc'] = le.fit_transform(df_ml['country'])
    
    # Feature Selection: Year, Region, and Confidence Interval Width
    X_cols = ['year', 'country_enc', 'ci_width']
    X = df_ml[X_cols]
    y = df_ml['Target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scaling is mandatory for SVM and Logistic Regression
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)
    
    tabs = st.tabs(["🌳 Decision Tree", "🛡️ Support Vector Machine", "📈 Logistic Regression"])
    
    # --- TAB 1: DECISION TREE ---
    with tabs[0]:
        st.subheader("Decision Tree Classifier (Non-Parametric)")
        st.info("**Strategy:** Recursive binary splitting based on Information Gain.")
        
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        st.metric("Model Accuracy", f"{acc*100:.2f}%", delta="High Variance Risk")
        
        col1, col2, col3 = st.columns(3)
        with col1: # Visual 1: Confusion Matrix
            st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale='Purples', 
                                       title="Confusion Matrix", x=['Low', 'High'], y=['Low', 'High']), use_container_width=True)
        with col2: # Visual 2: Feature Importance (Unique to Tree)
            feat_imp = pd.DataFrame({'Feature': X_cols, 'Importance': model.feature_importances_}).sort_values('Importance')
            st.plotly_chart(px.bar(feat_imp, x='Importance', y='Feature', orientation='h', 
                                   title="Feature Importance Split", color_discrete_sequence=['#722ed1']), use_container_width=True)
        with col3: # Visual 3: Professional Audit & Download
            if st.button("Generate Tree Audit", key="aud_dt"):
                report = get_professional_report(api_key, "Decision Tree", acc, cm, X_cols, X_cols[np.argmax(model.feature_importances_)])
                st.markdown(f"<div class='report-card'><pre style='color:white; font-size:11px;'>{report}</pre></div>", unsafe_allow_html=True)
                st.download_button("📥 Download Audit", data=report, file_name="SAVI_Audit_DT.txt")

    # --- TAB 2: SVM ---
    with tabs[1]:
        st.subheader("Support Vector Machine (RBF Kernel)")
        st.info("**Strategy:** Finding the optimal hyperplane in 3D Latent Space.")
        
        model = SVC(kernel='rbf', probability=True, random_state=42)
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        y_probs = model.predict_proba(X_test_sc)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        st.metric("Model Accuracy", f"{acc*100:.2f}%", delta="Stable Boundary")
        
        col1, col2, col3 = st.columns(3)
        with col1: # Visual 1: Confusion Matrix
            st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale='Blues', 
                                       title="Confusion Matrix", x=['Low', 'High'], y=['Low', 'High']), use_container_width=True)
        with col2: # Visual 2: Prediction Confidence (Unique to SVM)
            st.plotly_chart(px.histogram(y_probs, nbins=30, title="Prediction Confidence", 
                                          labels={'value': 'Risk Probability'}, color_discrete_sequence=['#00ffcc']), use_container_width=True)
        with col3: # Visual 3: AI Audit
            if st.button("Generate SVM Audit", key="aud_svm"):
                report = get_professional_report(api_key, "SVM", acc, cm, X_cols)
                st.markdown(f"<div class='report-card'><pre style='color:white; font-size:11px;'>{report}</pre></div>", unsafe_allow_html=True)
                st.download_button("📥 Download Audit", data=report, file_name="SAVI_Audit_SVM.txt")

    # --- TAB 3: LOGISTIC REGRESSION ---
    with tabs[2]:
        st.subheader("Logistic Regression (Baseline Probabilistic)")
        st.info("**Strategy:** Modeling log-odds of risk as a linear combination of features.")
        
        model = LogisticRegression().fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        st.metric("Model Accuracy", f"{acc*100:.2f}%", delta="Linear Baseline")
        
        col1, col2, col3 = st.columns(3)
        with col1: # Visual 1: Confusion Matrix
            st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale='Greens', 
                                       title="Confusion Matrix", x=['Low', 'High'], y=['Low', 'High']), use_container_width=True)
        with col2: # Visual 2: Feature Influence (Unique to Regression)
            coeffs = pd.DataFrame({'Feature': X_cols, 'Influence': model.coef_[0]})
            fig_coeff = px.bar(coeffs, x='Influence', y='Feature', orientation='h', title="Feature 'Pull' Risk")
            fig_coeff.update_traces(marker_color=['#ff4b4b' if x < 0 else '#00ffcc' for x in coeffs['Influence']])
            st.plotly_chart(fig_coeff, use_container_width=True)
        with col3: # Visual 3: AI Audit
            if st.button("Generate LR Audit", key="aud_lr"):
                report = get_professional_report(api_key, "Logistic Regression", acc, cm, X_cols)
                st.markdown(f"<div class='report-card'><pre style='color:white; font-size:11px;'>{report}</pre></div>", unsafe_allow_html=True)
                st.download_button("📥 Download Audit", data=report, file_name="SAVI_Audit_LR.txt")