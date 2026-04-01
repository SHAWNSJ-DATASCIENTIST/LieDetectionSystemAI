import streamlit as st
import cv2
import numpy as np
import pandas as pd
import serial
from tensorflow.keras.models import load_model

st.set_page_config(layout="wide")

st.markdown("<h1 style='text-align: center;'>Real-Time Emotion Detection</h1>", unsafe_allow_html=True)

# LOAD MODEL
model = load_model("model.h5")

labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# SERIAL SETUP
ser = serial.Serial("COM9", 115200, timeout=1)

# LAYOUT
col1, col2 = st.columns([1.6, 1])

# LEFT SIDE (CAMERA)
frame_placeholder = col1.empty()

# RIGHT SIDE (TOP)
chart_placeholder = col2.empty()
text_placeholder = col2.empty()

# RIGHT SIDE (BOTTOM → SENSOR CARDS)
col2.markdown("### Sensor Readings")

s_row1_col1, s_row1_col2 = col2.columns(2)
s_row2_col1, s_row2_col2 = col2.columns(2)

sensor1 = s_row1_col1.empty()
sensor2 = s_row1_col2.empty()
sensor3 = s_row2_col1.empty()
sensor4 = s_row2_col2.empty()

# CAMERA
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        st.error("Camera not working")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    emotion_text = "No face detected"
    confidence_text = ""
    probs = np.zeros(len(labels))

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        preds = model.predict(face, verbose=0)
        probs = preds[0]

        max_index = np.argmax(probs)
        emotion = labels[max_index]
        confidence = probs[max_index]

        emotion_text = emotion
        confidence_text = f"{confidence*100:.2f}%"

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        break

    # DISPLAY CAMERA
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame, channels="RGB", use_container_width=True)

    # BAR CHART
    df = pd.DataFrame(probs, index=labels, columns=["Probability"])
    chart_placeholder.bar_chart(df)

    # TEXT
    text_placeholder.markdown(
        f"""
        <div style='text-align:center; margin-top:20px;'>
            <h2>{emotion_text}</h2>
            <h4>Confidence: {confidence_text}</h4>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ---------------------------
    # SENSOR CARDS (STYLISH UI)
    # ---------------------------
    try:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8').strip()
            values = list(map(float, line.split(",")))

            if len(values) >= 4:
                v1, v2, v3, v4 = values[:4]

                def card(title, value):
                    return f"""
                    <div style="
                        background: linear-gradient(135deg, #1f1f1f, #2c2c2c);
                        padding: 20px;
                        border-radius: 15px;
                        text-align: center;
                        color: white;
                        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
                    ">
                        <h4 style="margin-bottom:10px; color:#aaa;">{title}</h4>
                        <h2 style="margin:0; font-size:32px;">{value:.2f}</h2>
                    </div>
                    """

                sensor1.markdown(card("Heart Rate", v1), unsafe_allow_html=True)
                sensor2.markdown(card("SPO2", v2), unsafe_allow_html=True)
                sensor3.markdown(card("Temperature", v3), unsafe_allow_html=True)
                sensor4.markdown(card("PIR Motion", v4), unsafe_allow_html=True)

    except:
        pass

cap.release()
ser.close()