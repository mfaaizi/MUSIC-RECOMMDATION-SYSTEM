🎧 Spotify Hit Prediction App  
A machine learning-based application that predicts whether a user will replay a song on Spotify, based on listening behavior and song metadata. Built with XGBoost for high accuracy and Streamlit for an intuitive user interface, this project demonstrates an end-to-end ML deployment pipeline using real-world data from KKBox’s Music Recommendation Challenge.

🚀 Features  
- Upload your own test CSV file and get replay predictions instantly  
- Fully automated data preprocessing, cleaning, and feature alignment  
- XGBoost-based binary classifier with `.pkl` model loading  
- Visual interface built with Streamlit (no need for manual coding)  
- Downloadable prediction results  
- Handles feature mismatches and missing values gracefully  

🧠 Tech Stack  
- Python  
- XGBoost  
- Pandas  
- NumPy  
- Streamlit  
- scikit-learn  

📁 Project Structure  
📦 spotify-hit-predictor/
├── streamlit_app.py # Main Streamlit web interface

├── train.py # Model training script

├── prepare_teston.py # Preprocessing and prediction script for uploaded files

├── data.py # Handles merging and cleaning of datasets

├── spotify_model.pkl # Pre-trained XGBoost model

├── train.csv # Training data

├── train_small.csv # Optional small dataset for faster testing

├── members.csv # User demographic data

├── songs.csv # Metadata for songs

├── song_extra_info.csv # Additional song information

├── sample_submission.csv # Sample format for submissions

├── Figure_1.png # Screenshot of UI (upload step)

├── Figure_2.png # Screenshot of UI (prediction results)


sql
Copy
Edit

💡 How It Works  
The user uploads a CSV file containing user-song interactions and metadata. The app preprocesses this data using the same logic applied during training (merging user and song information, handling missing values, transforming features). It then feeds the cleaned data into a pre-trained XGBoost model to predict whether a user will listen to the same song again. The predictions are shown in the UI and can be downloaded as a CSV file.

⚙️ Setup Instructions  
1. Clone the repository  
2. (Optional) Create and activate a virtual environment  
3. Install the dependencies:  
pip install -r requirements.txt

markdown
Copy
Edit
4. Run the app:  
streamlit run streamlit_app.py

kotlin
Copy
Edit
5. Open your browser at `http://localhost:8501` 
or follow the Streamlit URL  

📌 Use Case  
Developed as part of a music analytics initiative, this project aims to showcase how machine learning can personalize music recommendations based on user behavior and content features. Ideal for developers, data scientists, or students exploring recommender systems, model deployment, and interactive ML interfaces.
