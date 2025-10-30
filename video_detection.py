import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import argparse
import os

class ViolenceDetector:
    def __init__(self, model_path='model/violence_model.h5'):
        # Load the pre-trained model
        try:
            self.model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully!")
        except:
            print("Error: Could not load model. Make sure the model file exists.")
            exit()
        
        # Parameters
        self.sequence_length = 64
        self.image_height = 64
        self.image_width = 64
        self.frame_buffer = deque(maxlen=self.sequence_length)
        
    def preprocess_frame(self, frame):
        # Resize frame to model input size
        frame = cv2.resize(frame, (self.image_width, self.image_height))
        frame = frame / 255.0  # Normalize
        return frame
    
    def predict_violence(self, frames):
        # Convert frames to numpy array
        frames = np.array(frames)
        frames = np.expand_dims(frames, axis=0)  # Add batch dimension
        
        # Make prediction
        prediction = self.model.predict(frames, verbose=0)
        violence_probability = prediction[0][0]
        
        return violence_probability
    
    def detect_from_video(self, video_path):
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found.")
            return
        
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return
        
        print(f"Processing video: {video_path}")
        print("Press 'q' to quit")
        
        frame_count = 0
        violence_detected_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Preprocess frame
            processed_frame = self.preprocess_frame(frame)
            self.frame_buffer.append(processed_frame)
            
            # Make prediction when buffer is full
            if len(self.frame_buffer) == self.sequence_length:
                violence_prob = self.predict_violence(list(self.frame_buffer))
                
                # Determine if violence is detected (threshold = 0.5)
                is_violence = violence_prob > 0.5
                if is_violence:
                    violence_detected_frames += 1
                
                # Display result on frame
                color = (0, 0, 255) if is_violence else (0, 255, 0)
                status = "VIOLENCE DETECTED" if is_violence else "NORMAL"
                
                cv2.putText(frame, f"{status} ({violence_prob:.2f})", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
                cv2.putText(frame, f"Frame: {frame_count}", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Violence Detection', frame)
            
            # Exit on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Print summary
        total_predictions = max(1, frame_count - self.sequence_length + 1)
        violence_percentage = (violence_detected_frames / total_predictions) * 100
        
        print(f"\nVideo Analysis Complete:")
        print(f"Total frames: {frame_count}")
        print(f"Violence detected in {violence_detected_frames} predictions")
        print(f"Violence percentage: {violence_percentage:.2f}%")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    parser = argparse.ArgumentParser(description='Violence Detection from Video File')
    parser.add_argument('--video', '-v', required=True, help='Path to video file')
    parser.add_argument('--model', '-m', default='model/violence_model.h5', help='Path to model file')
    
    args = parser.parse_args()
    
    # Create detector
    detector = ViolenceDetector(args.model)
    
    # Process video
    detector.detect_from_video(args.video)

if __name__ == "__main__":
    main()