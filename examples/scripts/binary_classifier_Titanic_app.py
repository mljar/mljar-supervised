"""Export the completed Titanic tutorial model as a prediction app.

First run binary_classifier_Titanic.py. Then run this script from the same folder.
Install the app runtime with: pip install 'mljar-supervised[apps]==1.4.0'
"""
from supervised import AutoML

model = AutoML(results_path="AutoML_Titanic/automl")
model.app(path="Titanic_App", title="Titanic prediction demo")
print("Start locally: mercury --ip=127.0.0.1 --port=8000 --working-dir=Titanic_App")
