# Fish Species Classifier

A deep learning project that identifies fish species from an uploaded photo. The model is built with TensorFlow and Keras using MobileNetV2 transfer learning, and it runs as a local web application using Flask.

## Features

- Classifies fish images into 9 species
- Interactive web interface with drag-and-drop image upload
- Shows the predicted species along with confidence scores for every class
- Runs locally at http://localhost:5000

## Tech Stack

- Python
- TensorFlow / Keras (MobileNetV2)
- Flask
- HTML, CSS and JavaScript

## Project Structure

fish-app/
  app.py                  Flask server
  fish_model.keras        Trained model
  class_names.json        Class labels in model output order
  requirements.txt        Python dependencies
  templates/
    index.html            Web interface

## How to Run

1. Train the model in the notebook and save it as fish_model.keras along with class_names.json.
2. Place both files in the same folder as app.py.
3. Install the dependencies:

   pip install -r requirements.txt

4. Start the server:

   python app.py

5. Open http://localhost:5000 in your browser and upload a fish image.

## How It Works

The uploaded image is resized to 224x224 pixels and preprocessed in the same way as during training. The model then predicts probabilities for each species, and the web page displays the top prediction and the confidence for all classes.

## Current Status

This project is still in progress. I am working on improving model accuracy and adding support for more species.

## Feedback

Suggestions and feedback are welcome.
