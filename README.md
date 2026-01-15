This project is a Facial Emotion Detection System developed as a minor project.
It detects human facial expressions in real time using computer vision and deep learning techniques and classifies emotions such as Happy, Sad, Angry, Neutral, Surprise, Fear, etc.

The system uses face detection followed by a trained deep learning model to predict emotions from facial features.

Objectives:
    *Detect human faces from images/video using Haar Cascade
    *Classify facial emotions accurately using a trained model
    *Provide a simple and interactive interface
    *Demonstrate practical application of Machine Learning and Computer Vision

Technologies Used:

  *Programming Language: Python
  *Libraries & Frameworks:
  *OpenCV
  *TensorFlow / Keras
  *NumPy
  *Flask (for web interface, if applicable)
  *Frontend: HTML (Jinja templates)

minorproject/
│
├── main.py                         # Main application file
├── requirements.txt                # Required Python libraries
├── README.md                       # Project documentation
│
├── templates/
│   └── index.html                  # Frontend UI
│
├── project_doc/
│   ├── haarcascade_frontalface_default.xml
│   └── facial_emotion_detection_model.h5 (optional)

Note:
   The trained model file (.h5) may be excluded due to file size limitations.
   The project structure, logic, and implementation are fully provided.

      

      *Model: CNN-based trained emotion classification model
