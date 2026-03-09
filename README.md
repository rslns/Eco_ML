--> EcoML – Smart & Sustainable Machine Learning
EcoML is a Green AI Model Selection System that helps choose the most efficient machine learning model by considering not only prediction performance but also training time and carbon emissions
Traditional machine learning focuses mainly on accuracy, but training AI models consumes computational power and electricity, which leads to carbon emissions. EcoML addresses this issue by introducing an environmentally responsible approach to model selection.
The system compares multiple machine learning models and recommends the most sustainable model using a Green Score, which balances performance, computational efficiency, and environmental impact.
🚀 Features
Automatic detection of Classification or Regression problems
Dataset preprocessing and categorical data encoding
Training multiple machine learning models
Tracking training time
Measuring carbon emissions using CodeCarbon
Calculating a Green Score for sustainable model selection
Interactive Streamlit dashboard
Performance and energy visualization charts
Download trained model (.pkl file)
Generate PDF report of analysis
-->Machine Learning Models Used
The system evaluates multiple models and compares their efficiency.
Classification Models
Random Forest Classifier
Support Vector Machine (SVM)
Logistic Regression
K-Nearest Neighbors (KNN)
Regression Models
Random Forest Regressor
Support Vector Regressor (SVR)
Linear Regression
K-Nearest Neighbors Regressor
>Technologies Used
Python
Streamlit – Interactive web interface
Scikit-learn – Machine learning algorithms
CodeCarbon – Carbon emission tracking
Pandas & NumPy – Data processing
Matplotlib – Data visualization
Joblib – Model saving
ReportLab – PDF report generation
>Project Workflow
User uploads a CSV dataset
User selects the target column
System preprocesses the dataset
The program automatically detects if the problem is:
Classification
Regression
Multiple ML models are trained
For each model the system measures:
Performance
Training time
Carbon emissions
A Green Score is calculated based on weighted metrics
The system recommends the most sustainable model
> Green Score Formula
The Green Score balances model performance with efficiency.
Green Score is calculated using:
Green Score =
(Performance Weight × Normalized Performance)
− (Time Weight × Normalized Training Time)
− (Carbon Weight × Normalized Carbon Emission)
Users can adjust the weights in the sidebar settings.
> Application Interface
The application contains three main analysis tabs:
>Performance
Shows model accuracy or R² score comparison.
> Energy
Displays training time and carbon emission data.
->Recommendation
Suggests the best sustainable model and allows users to:
Download the trained model
Download the PDF analysis report
How to Run the Project
Install required libraries
pip install streamlit pandas numpy scikit-learn matplotlib joblib reportlab codecarbon
Run the Streamlit application
streamlit run app.py
Open the browser
Streamlit will open automatically at:
http://localhost:8501
Upload a dataset and start the Green AI analysis.
->Project Structure
EcoML/
app.py                # Streamlit web interface
green_ai_engine.py    # Core ML training and green score logic
-> Purpose of the Project
The purpose of EcoML is to encourage sustainable AI development by helping developers select machine learning models that are not only accurate but also energy-efficient and environmentally responsible.
->Future Improvements
Possible upgrades for this project:
Add Deep Learning model comparison
Real-time energy monitoring dashboard
Support for larger datasets
Deploy the system as a cloud-based AI service
Add automatic dataset analysis
