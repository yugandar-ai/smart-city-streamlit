import streamlit as st
import pandas as pd
import requests
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import json
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Smart City Analytics Platform", 
    page_icon="🏙️", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c3e50;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 3px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .domain-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        text-align: center;
    }
    .upload-area {
        border: 2px dashed #3498db;
        border-radius: 10px;
        padding: 2rem;
        text-align: center;
        background-color: #f8f9fa;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for each domain
def init_domain_session_state():
    domains = ['Public Safety', 'Traffic', 'Pollution', 'Water', 'Electricity']
    for domain in domains:
        domain_key = domain.lower().replace(' ', '_')
        keys = [
            f'{domain_key}_csv_data', 
            f'{domain_key}_api_data', 
            f'{domain_key}_combined_data', 
            f'{domain_key}_model', 
            f'{domain_key}_label_encoders',
            f'{domain_key}_feature_columns', 
            f'{domain_key}_target_column', 
            f'{domain_key}_model_trained',
            f'{domain_key}_predictions', 
            f'{domain_key}_feature_importance',
            f'{domain_key}_processed_data', 
            f'{domain_key}_area_column',
            f'{domain_key}_numeric_column',
            f'{domain_key}_api_url'
        ]
        for key in keys:
            if key not in st.session_state:
                st.session_state[key] = None

init_domain_session_state()

# Domain configurations
DOMAIN_CONFIGS = {
    "Public Safety": {
        "description": "Emergency response, crime data, incident management",
        "sample_columns": ["area", "response_time", "incident_type", "severity"],
        "api_example": "https://data.cityofnewyork.us/resource/erm2-nwe9.json",
        "icon": "🚨",
        "risk_levels": {
            "high": "High risk area - Immediate attention required",
            "medium": "Moderate risk area - Monitor closely",
            "low": "Safe area - Normal operations"
        }
    },
    "Traffic": {
        "description": "Traffic flow, congestion, accident data",
        "sample_columns": ["location", "traffic_volume", "speed", "accidents"],
        "api_example": "https://data.cityofnewyork.us/resource/h9gi-nx95.json",
        "icon": "🚗",
        "risk_levels": {
            "high": "Heavy traffic / High accident risk - Traffic management needed",
            "medium": "Moderate traffic - Normal monitoring",
            "low": "Normal traffic - No intervention needed"
        }
    },
    "Pollution": {
        "description": "Air quality, emissions, environmental data",
        "sample_columns": ["location", "pm25", "pm10", "aqi"],
        "api_example": "https://data.cityofnewyork.us/resource/c3uy-2p5v.json",
        "icon": "🌫",
        "risk_levels": {
            "high": "Air pollution high - PM2.5 dangerous. Avoid outdoor activity",
            "medium": "Moderate pollution - Sensitive groups should limit outdoor activity",
            "low": "Safe air quality - Normal outdoor activities allowed"
        }
    },
    "Water": {
        "description": "Water consumption, quality, distribution",
        "sample_columns": ["area", "consumption", "pressure", "quality"],
        "api_example": "https://data.cityofnewyork.us/resource/waf7-5gvc.json",
        "icon": "💧",
        "risk_levels": {
            "high": "High usage / Shortage risk - Water conservation needed",
            "medium": "Moderate usage - Normal monitoring",
            "low": "Normal usage - No action needed"
        }
    },
    "Electricity": {
        "description": "Power consumption, outages, grid status",
        "sample_columns": ["zone", "consumption_kwh", "voltage", "outage"],
        "api_example": "https://data.cityofnewyork.us/resource/7zzh-8gyz.json",
        "icon": "⚡",
        "risk_levels": {
            "high": "Overload risk - Load shedding possible",
            "medium": "Moderate load - Normal operations",
            "low": "Normal load - No issues"
        }
    }
}

# Title and description
st.markdown('<h1 class="main-header">🏙️ Smart City Data Engineering Platform</h1>', unsafe_allow_html=True)
st.markdown("### Professional Real-Time Analytics with Future Prediction")
st.markdown("Universal Platform for **Any CSV**, **Any API Format**, **Any Column Structure**")

# Domain Selection in Sidebar
st.sidebar.markdown("## 🏛️ Domain Selection")
selected_domain = st.sidebar.selectbox(
    "Select Domain:",
    options=list(DOMAIN_CONFIGS.keys()),
    index=0,
    help="Choose the domain for your analysis"
)

# Get domain-specific session state keys
domain_key = selected_domain.lower().replace(' ', '_')
csv_key = f'{domain_key}_csv_data'
api_key = f'{domain_key}_api_data'
combined_key = f'{domain_key}_combined_data'
model_key = f'{domain_key}_model'
encoders_key = f'{domain_key}_label_encoders'
features_key = f'{domain_key}_feature_columns'
target_key = f'{domain_key}_target_column'
trained_key = f'{domain_key}_model_trained'
predictions_key = f'{domain_key}_predictions'
importance_key = f'{domain_key}_feature_importance'
processed_key = f'{domain_key}_processed_data'
area_key = f'{domain_key}_area_column'
numeric_key = f'{domain_key}_numeric_column'
url_key = f'{domain_key}_api_url'

# Domain info in sidebar
st.sidebar.markdown(f"### {DOMAIN_CONFIGS[selected_domain]['icon']} {selected_domain}")
st.sidebar.markdown(f"*{DOMAIN_CONFIGS[selected_domain]['description']}*")

# File Upload Section in Sidebar
st.sidebar.markdown("### 📁 Data Upload")
uploaded_file = st.sidebar.file_uploader(
    f"Upload {selected_domain} CSV/Excel",
    type=['csv', 'xlsx', 'xls'],
    help=f"Drag and drop your {selected_domain} data file",
    key=f"upload_{domain_key}"
)

# Process uploaded file
if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        
        # Convert all columns to string to avoid pyarrow errors
        df = df.astype(str)
        
        st.session_state[csv_key] = df
        st.sidebar.success(f"✅ Loaded {len(df)} records for {selected_domain}")
        
    except Exception as e:
        st.sidebar.error(f"❌ Error loading file: {str(e)}")

# API Configuration in Sidebar
st.sidebar.markdown("### 🌐 API Configuration")
api_url = st.sidebar.text_input(
    "API URL:",
    value="",
    help=f"Enter {selected_domain} API URL",
    key=f"api_url_{domain_key}"
)

# Fetch API button
if st.sidebar.button("🔄 Fetch API Data", type="primary", key=f"fetch_{domain_key}"):
    if api_url:
        with st.spinner(f"Fetching {selected_domain} data from API..."):
            try:
                response = requests.get(api_url, timeout=30)
                response.raise_for_status()
                
                api_data = response.json()
                
                # Universal JSON parsing
                if isinstance(api_data, dict):
                    # Check for nested structures
                    if 'hourly' in api_data and isinstance(api_data['hourly'], dict):
                        # Open-meteo style
                        nested_data = api_data['hourly']
                        df_api = pd.DataFrame(nested_data)
                    elif 'data' in api_data:
                        # Generic nested data
                        nested_data = api_data['data']
                        df_api = pd.DataFrame(nested_data)
                    elif 'results' in api_data:
                        # Results style API
                        nested_data = api_data['results']
                        df_api = pd.DataFrame(nested_data)
                    else:
                        # Flat JSON
                        df_api = pd.DataFrame([api_data])
                elif isinstance(api_data, list):
                    # List of records
                    df_api = pd.DataFrame(api_data)
                else:
                    # Unknown format
                    df_api = pd.DataFrame([api_data])
                
                # Convert all columns to string to avoid pyarrow errors
                df_api = df_api.astype(str)
                
                st.session_state[api_key] = df_api
                st.session_state[url_key] = api_url
                st.sidebar.success(f"✅ Fetched {len(df_api)} records for {selected_domain}")
                
            except requests.exceptions.RequestException as e:
                st.sidebar.error(f"❌ API Request Error: {str(e)}")
            except json.JSONDecodeError as e:
                st.sidebar.error(f"❌ JSON Decode Error: {str(e)}")
            except Exception as e:
                st.sidebar.error(f"❌ Error processing API data: {str(e)}")
    else:
        st.sidebar.error("❌ Please enter an API URL")

# Main Content Area
st.markdown(f'<h2 class="section-header">{DOMAIN_CONFIGS[selected_domain]["icon"]} {selected_domain} Analytics</h2>', unsafe_allow_html=True)

# Data Status Dashboard
col1, col2, col3 = st.columns(3)

with col1:
    csv_status = "✅ Loaded" if st.session_state[csv_key] is not None else "❌ Not loaded"
    st.metric("📁 CSV Data", csv_status)

with col2:
    api_status = "✅ Loaded" if st.session_state[api_key] is not None else "❌ Not loaded"
    st.metric("🌐 API Data", api_status)

with col3:
    if st.session_state[csv_key] is not None or st.session_state[api_key] is not None:
        st.metric("🔄 Ready", "✅ Yes")
    else:
        st.metric("🔄 Ready", "❌ No data")

# Data Previews
if st.session_state[csv_key] is not None:
    st.subheader("📋 CSV Data Preview")
    st.info(f"📊 Records: {len(st.session_state[csv_key])} | Columns: {len(st.session_state[csv_key].columns)}")
    st.dataframe(st.session_state[csv_key].head(10), width='stretch')

if st.session_state[api_key] is not None:
    st.subheader("🌐 API Data Preview")
    st.info(f"📊 Records: {len(st.session_state[api_key])} | Columns: {len(st.session_state[api_key].columns)}")
    st.dataframe(st.session_state[api_key].head(10), width='stretch')

# Combine data if both exist
if st.session_state[csv_key] is not None and st.session_state[api_key] is not None:
    st.subheader("🔗 Data Combination")
    
    if st.button(f"🔗 Combine {selected_domain} CSV + API Data"):
        try:
            combined_df = pd.concat([st.session_state[csv_key], st.session_state[api_key]], ignore_index=True)
            st.session_state[combined_key] = combined_df
            st.success(f"✅ Combined {len(st.session_state[csv_key])} + {len(st.session_state[api_key])} = {len(combined_df)} records")
            st.dataframe(combined_df.head(10), width='stretch')
        except Exception as e:
            st.error(f"❌ Error combining data: {str(e)}")

# Column Selection Section
st.markdown('<h2 class="section-header">🎯 Column Selection</h2>', unsafe_allow_html=True)

# Determine which data to use
data_source = None
data_name = ""

if st.session_state[combined_key] is not None:
    data_source = st.session_state[combined_key]
    data_name = f"Combined {selected_domain} Data"
elif st.session_state[csv_key] is not None:
    data_source = st.session_state[csv_key]
    data_name = f"{selected_domain} CSV Data"
elif st.session_state[api_key] is not None:
    data_source = st.session_state[api_key]
    data_name = f"{selected_domain} API Data"

if data_source is not None:
    st.info(f"📋 Selecting columns from: {data_name}")
    
    # Dynamic column detection
    all_columns = list(data_source.columns)
    
    # Try to identify numeric columns
    numeric_candidates = []
    for col in all_columns:
        try:
            pd.to_numeric(data_source[col], errors='raise')
            numeric_candidates.append(col)
        except:
            pass
    
    # Categorical candidates
    categorical_candidates = [col for col in all_columns if col not in numeric_candidates]
    
    # Column selection UI
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**📍 Area/Location Column (Optional):**")
        area_col = st.selectbox(
            "Choose area/location column:",
            options=["None"] + categorical_candidates,
            index=0,
            key=f"area_col_{domain_key}"
        )
        if area_col != "None":
            st.session_state[area_key] = area_col
        else:
            st.session_state[area_key] = None
    
    with col2:
        st.write("**🔢 Numeric Column:**")
        if numeric_candidates:
            numeric_col = st.selectbox(
                "Choose numeric column:",
                options=numeric_candidates,
                index=0,
                key=f"numeric_col_{domain_key}"
            )
            st.session_state[numeric_key] = numeric_col
        else:
            st.error("❌ No numeric columns found")
            st.session_state[numeric_key] = None
    
    with col3:
        st.write("**🎯 Target Column:**")
        target_options = ["Auto-generate"] + numeric_candidates
        if st.session_state[numeric_key] and st.session_state[numeric_key] in target_options:
            target_options.remove(st.session_state[numeric_key])
        
        target_col = st.selectbox(
            "Choose target column:",
            options=target_options,
            index=0,
            key=f"target_col_{domain_key}"
        )
        if target_col != "Auto-generate":
            st.session_state[target_key] = target_col
        else:
            st.session_state[target_key] = None
    
    # Selection summary
    st.info(f"📋 {selected_domain} Selection: Area: {st.session_state[area_key] or 'None'} | Numeric: {st.session_state[numeric_key] or 'None'} | Target: {st.session_state[target_key] or 'Auto-generate'}")
    
    # Column statistics
    if st.session_state[numeric_key]:
        try:
            numeric_data = pd.to_numeric(data_source[st.session_state[numeric_key]], errors='coerce')
            col_stats = {
                'Count': len(numeric_data.dropna()),
                'Mean': numeric_data.mean(),
                'Std': numeric_data.std(),
                'Min': numeric_data.min(),
                'Max': numeric_data.max()
            }
            st.write(f"**📊 {st.session_state[numeric_key]} Statistics:**")
            st.json(col_stats)
        except:
            st.warning(f"Could not analyze {st.session_state[numeric_key]}")
    
    if st.session_state[area_key]:
        area_counts = data_source[st.session_state[area_key]].value_counts().head(10)
        st.write(f"**📍 {st.session_state[area_key]} Distribution:**")
        st.dataframe(area_counts)

else:
    st.warning(f"⚠️ Please upload {selected_domain} CSV file or fetch API data first")

# Machine Learning Section
st.markdown('<h2 class="section-header">🤖 Machine Learning Pipeline</h2>', unsafe_allow_html=True)

if data_source is not None and st.session_state[numeric_key]:
    ml_col1, ml_col2 = st.columns([1, 1])
    
    with ml_col1:
        st.subheader("🔧 Data Preprocessing")
        
        if st.button(f"🧹 Preprocess {selected_domain} Data", type="secondary", key=f"preprocess_{domain_key}"):
            with st.spinner("Preprocessing data..."):
                try:
                    # Create working copy
                    df_work = data_source.copy()
                    
                    # Select relevant columns
                    feature_cols = []
                    if st.session_state[area_key]:
                        feature_cols.append(st.session_state[area_key])
                    if st.session_state[numeric_key]:
                        feature_cols.append(st.session_state[numeric_key])
                    if st.session_state[target_key] and st.session_state[target_key] != "Auto-generate":
                        feature_cols.append(st.session_state[target_key])
                    
                    df_work = df_work[feature_cols].copy()
                    
                    # Convert to appropriate types
                    for col in feature_cols:
                        if col == st.session_state[numeric_key] or col == st.session_state[target_key]:
                            df_work[col] = pd.to_numeric(df_work[col], errors='coerce')
                        else:
                            df_work[col] = df_work[col].astype(str)
                    
                    # Remove rows with missing values
                    initial_count = len(df_work)
                    df_work = df_work.dropna()
                    final_count = len(df_work)
                    
                    if initial_count != final_count:
                        st.warning(f"⚠️ Removed {initial_count - final_count} rows with missing values")
                    
                    if len(df_work) < 10:
                        st.error("❌ Not enough data for preprocessing (minimum 10 records required)")
                        st.stop()
                    
                    # Encode categorical variables
                    label_encoders = {}
                    encoded_features = []
                    
                    for col in feature_cols:
                        if df_work[col].dtype == 'object':
                            le = LabelEncoder()
                            df_work[f'{col}_encoded'] = le.fit_transform(df_work[col])
                            label_encoders[col] = le
                            encoded_features.append(f'{col}_encoded')
                            df_work.drop(col, axis=1, inplace=True)
                        else:
                            encoded_features.append(col)
                    
                    # Generate target if not specified
                    if st.session_state[target_key] is None or st.session_state[target_key] == "Auto-generate":
                        if st.session_state[area_key] and f'{st.session_state[area_key]}_encoded' in df_work.columns:
                            area_encoded = df_work[f'{st.session_state[area_key]}_encoded']
                            df_work['target'] = (df_work[st.session_state[numeric_key]] * 0.5 + 
                                              area_encoded * 0.3 + 
                                              np.random.normal(0, 0.1, len(df_work)))
                        else:
                            df_work['target'] = (df_work[st.session_state[numeric_key]] * 0.7 + 
                                              np.random.normal(0, 0.1, len(df_work)))
                        target_col_name = 'target'
                    else:
                        target_col_name = st.session_state[target_key]
                    
                    # Ensure target is not in features
                    feature_cols_for_ml = [col for col in encoded_features if col != target_col_name]
                    
                    st.session_state[features_key] = feature_cols_for_ml
                    st.session_state[target_key] = target_col_name
                    st.session_state[encoders_key] = label_encoders
                    st.session_state[processed_key] = df_work
                    
                    st.success(f"✅ {selected_domain} data preprocessed successfully! {len(df_work)} records ready")
                    st.info(f"📋 Features: {feature_cols_for_ml} → Target: {target_col_name}")
                    
                    # Show processed data preview
                    st.dataframe(df_work.head(), width='stretch')
                    
                except Exception as e:
                    st.error(f"❌ Preprocessing error: {str(e)}")
                    st.stop()
    
    with ml_col2:
        st.subheader("🎯 Model Training")
        
        if st.session_state[processed_key] is not None:
            if st.button(f"🚀 Train {selected_domain} Model", type="primary", key=f"train_{domain_key}"):
                with st.spinner("Training RandomForestRegressor..."):
                    try:
                        # Prepare features and target
                        df_processed = st.session_state[processed_key]
                        X = df_processed[st.session_state[features_key]]
                        y = df_processed[st.session_state[target_key]]
                        
                        # Ensure data is numeric
                        X = X.apply(pd.to_numeric, errors='coerce')
                        y = pd.to_numeric(y, errors='coerce')
                        
                        # Remove any remaining NaN values
                        mask = ~(X.isnull().any(axis=1) | y.isnull())
                        X = X[mask]
                        y = y[mask]
                        
                        if len(X) < 10:
                            st.error("❌ Not enough valid data for training (minimum 10 records required)")
                            st.stop()
                        
                        # Dynamic test size to avoid empty splits
                        test_size = min(0.2, max(0.1, 10/len(X)))
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=42
                        )
                        
                        # Train model
                        model = RandomForestRegressor(
                            n_estimators=100,
                            random_state=42,
                            max_depth=10,
                            min_samples_split=2,
                            min_samples_leaf=1
                        )
                        model.fit(X_train, y_train)
                        
                        # Store model
                        st.session_state[model_key] = model
                        st.session_state[trained_key] = True
                        
                        # Calculate metrics
                        y_pred = model.predict(X_test)
                        mse = mean_squared_error(y_test, y_pred)
                        r2 = r2_score(y_test, y_pred)
                        mae = mean_absolute_error(y_test, y_pred)
                        
                        # Feature importance
                        feature_imp = pd.DataFrame({
                            'Feature': st.session_state[features_key],
                            'Importance': model.feature_importances_
                        }).sort_values('Importance', ascending=False)
                        
                        st.session_state[importance_key] = feature_imp
                        
                        st.success(f"✅ {selected_domain} model trained successfully!")
                        st.info(f"📊 Training data: {len(X_train)} samples | Test data: {len(X_test)} samples")
                        
                        # Display metrics
                        st.subheader("📈 Model Performance")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("MSE", f"{mse:.4f}")
                        with col2:
                            st.metric("R² Score", f"{r2:.4f}")
                        with col3:
                            st.metric("MAE", f"{mae:.4f}")
                        
                        # Performance assessment
                        if r2 > 0.7:
                            st.success("🎉 Excellent model performance!")
                        elif r2 > 0.5:
                            st.info("👍 Good model performance")
                        else:
                            st.warning("⚠️ Model performance could be improved")
                        
                    except Exception as e:
                        st.error(f"❌ Training error: {str(e)}")
                        st.stop()

# Prediction Section
st.markdown('<h2 class="section-header">🔮 Predictions & Insights</h2>', unsafe_allow_html=True)

if st.session_state[trained_key] and st.session_state[model_key] is not None:
    pred_col1, pred_col2 = st.columns([2, 1])
    
    with pred_col1:
        st.subheader(f"🎯 {selected_domain} Prediction")
        
        # Create input fields for each feature
        input_data = {}
        
        for i, feature in enumerate(st.session_state[features_key]):
            if feature.endswith('_encoded'):
                original_feature = feature.replace('_encoded', '')
                
                if original_feature in st.session_state[encoders_key]:
                    le = st.session_state[encoders_key][original_feature]
                    options = list(le.classes_)
                    input_data[feature] = st.selectbox(
                        f"Select {original_feature}:",
                        options=options,
                        key=f"pred_{domain_key}_{i}"
                    )
            else:
                # Numeric feature
                if st.session_state[processed_key] is not None:
                    col_data = st.session_state[processed_key][feature]
                    min_val = float(col_data.min())
                    max_val = float(col_data.max())
                    mean_val = float(col_data.mean())
                    
                    input_data[feature] = st.number_input(
                        f"Enter {feature}:",
                        min_value=min_val,
                        max_value=max_val,
                        value=mean_val,
                        step=(max_val - min_val) / 100 if max_val != min_val else 0.1,
                        key=f"pred_{domain_key}_{i}"
                    )
        
        # Prediction button
        if st.button(f"🚀 Predict {selected_domain}", type="primary", key=f"predict_{domain_key}"):
            try:
                # Prepare input for prediction
                pred_array = []
                
                for feature in st.session_state[features_key]:
                    if feature.endswith('_encoded'):
                        original_feature = feature.replace('_encoded', '')
                        le = st.session_state[encoders_key][original_feature]
                        encoded_value = le.transform([input_data[feature]])[0]
                        pred_array.append(encoded_value)
                    else:
                        pred_array.append(float(input_data[feature]))
                
                # Make prediction
                prediction = st.session_state[model_key].predict([pred_array])[0]
                
                # Display result
                st.success(f"🎯 Predicted {st.session_state[target_key]}: {prediction:.4f}")
                
                # Store prediction
                if st.session_state[predictions_key] is None:
                    st.session_state[predictions_key] = []
                
                st.session_state[predictions_key].append({
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'domain': selected_domain,
                    'input': input_data.copy(),
                    'prediction': float(prediction)
                })
                
                # Prediction Summary Section
                st.markdown('<h2 class="section-header">📋 Prediction Summary</h2>', unsafe_allow_html=True)
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.subheader("📊 Prediction Details")
                    
                    # Get selected values for display
                    selected_area = "None"
                    selected_numeric = "None"
                    
                    for feature, value in input_data.items():
                        if feature.endswith('_encoded'):
                            original_feature = feature.replace('_encoded', '')
                            selected_area = value
                        else:
                            selected_numeric = value
                    
                    st.markdown(f"""
                    **1. Selected Domain:** {selected_domain} {DOMAIN_CONFIGS[selected_domain]['icon']}
                    
                    **2. Selected Location:** {selected_area}
                    
                    **3. Selected Numeric Value:** {selected_numeric}
                    
                    **4. Selected Target Column:** {st.session_state[target_key]}
                    
                    **5. Model Used:** RandomForestRegressor
                    
                    **6. Predicted Value:** {prediction:.4f}
                    """)
                
                with summary_col2:
                    st.subheader("🎯 Risk Assessment")
                    
                    # Determine risk level based on prediction
                    if selected_domain == "Pollution":
                        if prediction > 100:
                            risk_level = "high"
                            risk_color = "error"
                        elif prediction > 50:
                            risk_level = "medium"
                            risk_color = "warning"
                        else:
                            risk_level = "low"
                            risk_color = "success"
                    elif selected_domain == "Public Safety":
                        if prediction > 30:
                            risk_level = "high"
                            risk_color = "error"
                        elif prediction > 15:
                            risk_level = "medium"
                            risk_color = "warning"
                        else:
                            risk_level = "low"
                            risk_color = "success"
                    elif selected_domain == "Traffic":
                        if prediction > 1000:
                            risk_level = "high"
                            risk_color = "error"
                        elif prediction > 500:
                            risk_level = "medium"
                            risk_color = "warning"
                        else:
                            risk_level = "low"
                            risk_color = "success"
                    elif selected_domain == "Water":
                        if prediction > 1000:
                            risk_level = "high"
                            risk_color = "error"
                        elif prediction > 500:
                            risk_level = "medium"
                            risk_color = "warning"
                        else:
                            risk_level = "low"
                            risk_color = "success"
                    elif selected_domain == "Electricity":
                        if prediction > 10000:
                            risk_level = "high"
                            risk_color = "error"
                        elif prediction > 5000:
                            risk_level = "medium"
                            risk_color = "warning"
                        else:
                            risk_level = "low"
                            risk_color = "success"
                    else:
                        risk_level = "medium"
                        risk_color = "warning"
                    
                    # Display risk assessment
                    risk_message = DOMAIN_CONFIGS[selected_domain]['risk_levels'][risk_level]
                    
                    if risk_color == "error":
                        st.error(f"🚨 {risk_message}")
                    elif risk_color == "warning":
                        st.warning(f"⚠️ {risk_message}")
                    else:
                        st.success(f"✅ {risk_message}")
                
                # Dynamic Description Section
                st.subheader("📝 Dynamic Description")
                
                desc_col1, desc_col2 = st.columns(2)
                
                with desc_col1:
                    st.markdown(f"""
                    ### 📍 Location Analysis
                    
                    **Location:** {selected_area}
                    **Input Value:** {selected_numeric}
                    **Predicted Value:** {prediction:.4f}
                    
                    **What This Means:**
                    The model predicts that for {selected_area} with the given parameters,
                    the expected {st.session_state[target_key]} will be {prediction:.4f}.
                    """)
                    
                    # Domain-specific meaning
                    if selected_domain == "Pollution":
                        st.info(f"""
                        **Pollution Analysis:**
                        - PM2.5/AQI Level: {prediction:.2f}
                        - Air Quality: {'Poor' if prediction > 100 else 'Moderate' if prediction > 50 else 'Good'}
                        - Health Impact: {'High - Avoid outdoor activities' if prediction > 100 else 'Moderate - Limit outdoor time' if prediction > 50 else 'Low - Normal activities'}
                        """)
                    
                    elif selected_domain == "Public Safety":
                        st.info(f"""
                        **Safety Analysis:**
                        - Risk Level: {prediction:.2f}
                        - Response Priority: {'High - Immediate dispatch' if prediction > 30 else 'Medium - Standard response' if prediction > 15 else 'Low - Normal monitoring'}
                        - Resource Need: {'Emergency services required' if prediction > 30 else 'Standard patrol' if prediction > 15 else 'Routine monitoring'}
                        """)
                    
                    elif selected_domain == "Traffic":
                        st.info(f"""
                        **Traffic Analysis:**
                        - Traffic Volume: {prediction:.0f} vehicles
                        - Congestion Level: {'Heavy - Traffic management needed' if prediction > 1000 else 'Moderate - Monitor closely' if prediction > 500 else 'Light - Normal flow'}
                        - Accident Risk: {'High' if prediction > 1000 else 'Medium' if prediction > 500 else 'Low'}
                        """)
                    
                    elif selected_domain == "Water":
                        st.info(f"""
                        **Water Analysis:**
                        - Consumption: {prediction:.0f} units
                        - Supply Status: {'High demand - Conservation needed' if prediction > 1000 else 'Moderate demand - Monitor' if prediction > 500 else 'Normal demand'}
                        - Shortage Risk: {'High' if prediction > 1000 else 'Medium' if prediction > 500 else 'Low'}
                        """)
                    
                    elif selected_domain == "Electricity":
                        st.info(f"""
                        **Power Analysis:**
                        - Load: {prediction:.0f} kWh
                        - Grid Status: {'Overload risk - Load shedding possible' if prediction > 10000 else 'High load - Monitor' if prediction > 5000 else 'Normal load'}
                        - Supply Adequacy: {'Inadequate' if prediction > 10000 else 'Adequate but monitored' if prediction > 5000 else 'Fully adequate'}
                        """)
                
                with desc_col2:
                    st.markdown("""
                    ### 🏙️ Smart City Applications
                    
                    **How This Helps:**
                    - **Real-time Monitoring** - Track current conditions
                    - **Resource Allocation** - Deploy resources efficiently  
                    - **Emergency Planning** - Prepare for high-risk scenarios
                    - **Policy Making** - Create data-driven regulations
                    - **Citizen Services** - Provide better public services
                    - **Infrastructure Planning** - Plan for future needs
                    
                    **Benefits for Government:**
                    - Data-driven decision making
                    - Cost optimization
                    - Improved public safety
                    - Better resource management
                    - Enhanced citizen satisfaction
                    """)
                
                # Technical Details
                with st.expander("🔧 Technical Details"):
                    st.markdown(f"""
                    **Model Information:**
                    - Algorithm: RandomForestRegressor
                    - Features Used: {len(st.session_state[features_key])} columns
                    - Training Data: {len(st.session_state[processed_key])} records
                    - Prediction Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    
                    **Input Parameters:**
                    - Domain: {selected_domain}
                    - Location: {selected_area}
                    - Feature Columns: {st.session_state[features_key]}
                    - Target Variable: {st.session_state[target_key]}
                    
                    **Model Performance:**
                    - Uses ensemble learning to reduce overfitting
                    - Feature importance identifies key factors
                    - Predictions based on historical patterns
                    """)
                
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
    
    with pred_col2:
        st.subheader("📊 Feature Importance")
        
        if st.session_state[importance_key] is not None:
            st.dataframe(st.session_state[importance_key], width='stretch')
            
            # Plot feature importance
            st.bar_chart(
                st.session_state[importance_key].set_index('Feature')['Importance']
            )
        
        # Data source info
        st.subheader("📊 Data Info")
        st.metric("Domain", selected_domain)
        st.metric("Data Source", data_name)
        if data_source is not None:
            st.metric("Total Records", len(data_source))

# Prediction History
if st.session_state[predictions_key] is not None and st.session_state[predictions_key]:
    st.subheader("📜 Prediction History")
    
    pred_history = pd.DataFrame(st.session_state[predictions_key])
    st.dataframe(pred_history, width='stretch')

# Dashboard Summary
st.markdown('<h2 class="section-header">📈 Dashboard Summary</h2>', unsafe_allow_html=True)

summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

with summary_col1:
    data_records = len(data_source) if data_source is not None else 0
    st.metric("📁 Total Records", data_records)

with summary_col2:
    api_records = len(st.session_state[api_key]) if st.session_state[api_key] is not None else 0
    st.metric("🌐 API Records", api_records)

with summary_col3:
    csv_records = len(st.session_state[csv_key]) if st.session_state[csv_key] is not None else 0
    st.metric("📋 CSV Records", csv_records)

with summary_col4:
    pred_count = len(st.session_state[predictions_key]) if st.session_state[predictions_key] is not None else 0
    st.metric("🔮 Predictions", pred_count)

# Footer
st.markdown("---")
st.markdown("### 🏙️ Professional Smart City Analytics Platform")
st.markdown("**Universal Multi-Domain Version** - Works with Any Data Source")
st.markdown(f"**Current Domain:** {selected_domain} {DOMAIN_CONFIGS[selected_domain]['icon']} | **Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
