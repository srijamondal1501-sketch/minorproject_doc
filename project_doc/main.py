from flask import Flask, render_template, Response
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import cv2
import numpy as np

app = Flask(__name__)

# Load model
model = load_model("facial_emotion_detection_model.h5")
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

camera = None  # Global camera variable

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def gen_frames():
    global camera

    while True:
        if camera is None:
            break

        success, frame = camera.read()
        if not success:
            break

        # Convert frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # Preprocess emotion ROI
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img, (48, 48))
            face_img = face_img.astype("float") / 255.0
            face_img = img_to_array(face_img)
            face_img = np.expand_dims(face_img, axis=0)

            # Prediction
            prediction = model.predict(face_img)[0]
            max_index = np.argmax(prediction)
            label = class_names[max_index]
            confidence = prediction[max_index] * 100  # percentage

            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 255), 2)

            # Label + confidence
            text = f"{label} ({confidence:.2f}%)"
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2)

        # Encode frame for streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/start_camera")
def video_feed():
    global camera
    camera = cv2.VideoCapture(0)
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stop_camera")
def stop_camera():
    global camera
    if camera is not None:
        camera.release()
        camera = None
    return "Camera stopped"


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)