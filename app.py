from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
app = Flask(__name__)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
def preprocess(eye_img):
    gray     = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    filtered = cv2.medianBlur(enhanced, 3)
    return filtered
def extract_eye_features(eye_img, filtered):
    h, w = filtered.shape
    cx1 = int(w * 0.30); cx2 = int(w * 0.70)
    cy1 = int(h * 0.30); cy2 = int(h * 0.70)
    pupil_region = filtered[cy1:cy2, cx1:cx2]

    pupil_brightness = float(np.mean(pupil_region))
    brightness       = float(np.mean(filtered))

    b = eye_img[:,:,0]; g = eye_img[:,:,1]; r = eye_img[:,:,2]
    pupil_r = r[cy1:cy2, cx1:cx2]
    pupil_g = g[cy1:cy2, cx1:cx2]
    pupil_b = b[cy1:cy2, cx1:cx2]
    whiteness = float(np.mean(
        (pupil_r.astype(float) + pupil_g.astype(float) + pupil_b.astype(float)) / 3
    ))

    redness  = float(np.mean(r.astype(float) - g.astype(float)))
    contrast = float(np.std(filtered))

    edges   = cv2.Canny(filtered, 40, 120)
    texture = float(np.sum(edges > 0)) / float(edges.size)

    dark_pixels     = np.sum(pupil_region < 60)
    pupil_dark_ratio = dark_pixels / max(pupil_region.size, 1)

    return {
        "pupil_brightness": pupil_brightness,
        "brightness":       brightness,
        "whiteness":        whiteness,
        "redness":          redness,
        "contrast":         contrast,
        "texture":          texture,
        "pupil_dark_ratio": pupil_dark_ratio,
    }
def classify_eye(f):
    scores = {"Cataract": 0.0, "Glaucoma": 0.0, "Normal": 0.0}

    # CATARACT: white/cloudy pupil, low contrast
    if f["whiteness"] > 140:       scores["Cataract"] += 0.45
    if f["whiteness"] > 120:       scores["Cataract"] += 0.15
    if f["contrast"] < 35:         scores["Cataract"] += 0.20
    if f["pupil_dark_ratio"] < 0.25: scores["Cataract"] += 0.20

    # GLAUCOMA: redness, dark, high texture
    if f["redness"] > 18:          scores["Glaucoma"] += 0.35
    if f["brightness"] < 75:       scores["Glaucoma"] += 0.25
    if f["texture"] > 0.15:        scores["Glaucoma"] += 0.20
    if f["contrast"] > 65:         scores["Glaucoma"] += 0.20

    # NORMAL: dark pupil, balanced contrast, no redness
    if f["pupil_dark_ratio"] > 0.40: scores["Normal"] += 0.35
    if 35 <= f["contrast"] <= 65:    scores["Normal"] += 0.25
    if f["redness"] < 10:            scores["Normal"] += 0.25
    if f["whiteness"] < 110:         scores["Normal"] += 0.15

    predicted = max(scores, key=scores.get)

    if scores[predicted] < 0.05:
        if f["whiteness"] > 130:   predicted = "Cataract"
        elif f["redness"] > 18:    predicted = "Glaucoma"
        else:                      predicted = "Normal"

    return predicted, {k: round(v, 3) for k, v in scores.items()}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file     = request.files['image']
    contents = file.read()
    nparr    = np.frombuffer(contents, np.uint8)
    img      = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    eye_img = None

    for (fx, fy, fw, fh) in faces:
        roi_gray  = gray[fy:fy+fh, fx:fx+fw]
        roi_color = img[fy:fy+fh, fx:fx+fw]
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10)
        if len(eyes) > 0:
            ex, ey, ew, eh = eyes[0]
            eye_img = roi_color[ey:ey+eh, ex:ex+ew]
            break

    if eye_img is None:
        h, w = img.shape[:2]
        eye_img = img[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]

    eye_img  = cv2.resize(eye_img, (128, 128))
    filtered = preprocess(eye_img)
    features = extract_eye_features(eye_img, filtered)
    predicted, scores = classify_eye(features)

    return jsonify({
        'disease':  predicted,
        'scores':   scores,
        'features': {k: round(v, 3) for k, v in features.items()},
    })

if __name__ == '__main__':
    app.run(debug=True)
