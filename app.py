import cv2
from tensorflow.keras.preprocessing.image import img_to_array
import os
import numpy as np
from tensorflow.keras.models import model_from_json
from flask import Flask, request, jsonify
import uuid  # For unique temp filenames
import logging  # For debugging

app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

root_dir = os.getcwd()

# Load Face Detection Model
face_cascade = cv2.CascadeClassifier("models/haarcascade_frontalface_default.xml")

# Load Anti-Spoofing Model graph
json_file = open('antispoofing_models/antispoofing_model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
model = model_from_json(loaded_model_json)

# Load antispoofing model weights
model.load_weights('antispoofing_models/antispoofing_model.h5')
print("Model loaded from disk")
logger.info("Anti-spoofing model loaded successfully")

@app.route('/evaluate', methods=['POST'])
def evaluate():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({"error": "No video file selected"}), 400
    
    # Save to unique temp file
    unique_id = str(uuid.uuid4())
    temp_path = os.path.join(root_dir, f"temp_video_{unique_id}.mp4")
    file.save(temp_path)
    
    try:
        video = cv2.VideoCapture(temp_path)
        real_count = 0
        total_count = 0
        frame_skip = 5  # Process every 5th frame for speed (adjust as needed)
        frame_count = 0
        
        while True:
            ret, frame = video.read()
            if not ret:
                break
            frame_count += 1
            if frame_count % frame_skip != 0:
                continue  # Skip frame
            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    face = frame[y-5:y+h+5, x-5:x+w+5]
                    resized_face = cv2.resize(face, (160, 160))
                    resized_face = resized_face.astype("float") / 255.0
                    resized_face = np.expand_dims(resized_face, axis=0)
                    preds = model.predict(resized_face, verbose=0)[0]  # verbose=0 to reduce logs
                    if preds <= 0.5:  # real
                        real_count += 1
                    total_count += 1
            except Exception as e:
                logger.warning(f"Error processing frame {frame_count}: {e}")
                continue
        
        video.release()
        os.remove(temp_path)
        
        if total_count == 0:
            logger.warning("No faces detected in video")
            return jsonify({"valid": False, "message": "No faces detected", "real_count": 0, "total_count": 0})
        
        percent_real = (real_count / total_count) * 100
        valid = percent_real >= 80
        logger.info(f"Evaluation complete: {real_count}/{total_count} real ({percent_real:.1f}%), valid={valid}")
        
        return jsonify({
            "valid": valid,
            "percent_real": percent_real,
            "real_count": real_count,
            "total_count": total_count
        })
    
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        logger.error(f"Unexpected error during evaluation: {e}")
        return jsonify({"error": "Processing failed", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)