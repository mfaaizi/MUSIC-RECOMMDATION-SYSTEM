import streamlit as st
import pandas as pd
import xgboost as xgb
import joblib
import numpy as np

st.set_page_config(page_title="🎧 Music Recommendation Predictor", layout="wide")

st.title("🎵 Music Recommendation Prediction App")
st.markdown("Upload your test data and get predictions using the trained XGBoost model.")

# Load data files
@st.cache_data
def load_reference_data():
    songs = pd.read_csv("songs.csv")
    song_extra = pd.read_csv("song_extra_info.csv")
    members = pd.read_csv("members.csv")
    return songs, song_extra, members

songs, song_extra, members = load_reference_data()

# Load model
@st.cache_resource
def load_model():
    return joblib.load("spotify_model.pkl")

model = load_model()

# File uploader
uploaded_file = st.file_uploader("📤 Upload test data CSV file", type=["csv"])

if uploaded_file is not None:
    try:
        test_df = pd.read_csv(uploaded_file)
        st.success("✅ Test data loaded!")

        # Merge datasets like in training
        st.info("🔗 Merging datasets to match training structure...")
        test_df = test_df.merge(songs, on='song_id', how='left')
        test_df = test_df.merge(song_extra, on='song_id', how='left')
        test_df = test_df.merge(members, on='msno', how='left')

        # Preprocess
        st.info("🧹 Applying preprocessing steps...")

        # Dates
        test_df['registration_init_time'] = pd.to_datetime(test_df['registration_init_time'], format='%Y%m%d', errors='coerce')
        test_df['expiration_date'] = pd.to_datetime(test_df['expiration_date'], format='%Y%m%d', errors='coerce')
        test_df['membership_days'] = (test_df['expiration_date'] - test_df['registration_init_time']).dt.days
        test_df['registration_year'] = test_df['registration_init_time'].dt.year
        test_df['song_length_minutes'] = test_df['song_length'] / 60000  # Fixed: was /60, should be /60000

        # Drop unused columns
        drop_cols = ['song_length', 'registration_init_time', 'expiration_date', 'target', 'name', 'isrc']
        test_df.drop(columns=[col for col in drop_cols if col in test_df.columns], inplace=True)

        # Fill missing values
        numeric_cols = test_df.select_dtypes(include=['float64', 'int64']).columns
        test_df[numeric_cols] = test_df[numeric_cols].fillna(0)
        
        object_cols = test_df.select_dtypes(include='object').columns
        test_df[object_cols] = test_df[object_cols].fillna('unknown')

        # Add missing features with default values
        missing_features = ['language', 'bd', 'registered_via', 'city']
        for feature in missing_features:
            if feature not in test_df.columns:
                if feature == 'bd':
                    test_df[feature] = 0  # Default age
                else:
                    test_df[feature] = 'unknown'  # Default string value

        # Define the EXACT feature order the model expects
        model_expected_features = [
            'msno', 'song_id', 'source_system_tab', 'source_screen_name', 
            'source_type', 'genre_ids', 'artist_name', 'composer', 
            'lyricist', 'language', 'city', 'bd', 'gender', 'registered_via', 
            'membership_days', 'song_length_minutes', 'registration_year'
        ]

        # Ensure all expected features exist
        for feature in model_expected_features:
            if feature not in test_df.columns:
                st.warning(f"Missing feature: {feature}. Adding with default value.")
                if feature == 'bd':
                    test_df[feature] = 0
                else:
                    test_df[feature] = 'unknown'

        # Encode categorical features
        st.info("🔤 Encoding categorical features...")
        for col in test_df.select_dtypes(include='object').columns:
            test_df[col] = test_df[col].astype('category').cat.codes

        # CRITICAL: Reorder columns to match model's expected order
        test_df = test_df[model_expected_features]
        
        st.success(f"✅ Features aligned and reordered. Shape: {test_df.shape}")
        st.success(f"✅ Feature order: {test_df.columns.tolist()}")

        # Display feature summary
        with st.expander("📊 Feature Summary"):
            st.write("Model expected features:", model_expected_features)
            st.write("Test data features:", test_df.columns.tolist())
            st.write("Test data sample:")
            st.write(test_df.head())

        # Predict
        st.info("🤖 Making predictions...")
        predictions = model.predict(test_df)
        prediction_probabilities = model.predict_proba(test_df)[:, 1]
        
        # Add predictions to results
        results_df = test_df.copy()
        results_df['prediction'] = predictions
        results_df['prediction_probability'] = prediction_probabilities

        # Display results
        st.subheader("✅ Predictions")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Predictions", len(predictions))
            st.metric("Predicted Replays", int(predictions.sum()))
        
        with col2:
            replay_rate = predictions.mean()
            st.metric("Predicted Replay Rate", f"{replay_rate:.2%}")
            avg_probability = prediction_probabilities.mean()
            st.metric("Average Probability", f"{avg_probability:.3f}")

        # Show sample predictions
        st.write("**Sample Predictions:**")
        display_cols = ['prediction', 'prediction_probability']
        st.write(results_df[display_cols].head(10))

        # Download results
        csv = results_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Predictions CSV", 
            data=csv, 
            file_name="predictions.csv", 
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"❌ An error occurred while processing the file:\n\n{str(e)}")
        
        # Show more detailed error information for debugging
        import traceback
        with st.expander("🔍 Debug Information"):
            st.code(traceback.format_exc())

# Add sidebar with information
st.sidebar.header("📋 Model Information")
st.sidebar.write("This app predicts whether a user will replay a song based on:")
st.sidebar.write("• User demographics")
st.sidebar.write("• Song characteristics") 
st.sidebar.write("• Listening context")
st.sidebar.write("• Historical patterns")

st.sidebar.write("**Required Features:**")
model_features = [
    'msno', 'song_id', 'source_system_tab', 'source_screen_name', 
    'source_type', 'genre_ids', 'artist_name', 'composer', 
    'lyricist', 'language', 'city', 'bd', 'gender', 'registered_via', 
    'membership_days', 'song_length_minutes', 'registration_year'
]

for i, feature in enumerate(model_features, 1):
    st.sidebar.write(f"{i}. {feature}")

st.sidebar.markdown("---")
st.sidebar.write("**Upload Format:** CSV file with test data")
st.sidebar.write("**Output:** Predictions with probabilities")