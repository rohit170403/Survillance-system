import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.model import ViolenceModel
from collections import deque
import time

class SimpleCameraDetector:
    def __init__(self):
        print("Loading violence detection model...")
        try:
            # Initialize the violence model with default parameters
            self.model = ViolenceModel(clip_size=64, memory=3, threshold=60, frame_dims=(224,224,3))
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Make sure all model files are present and dependencies are installed.")
            exit()
        
        # Parameters
        self.clip_size = 64
        self.frame_buffer = deque(maxlen=self.clip_size)
        
        # Statistics
        self.violence_count = 0
        self.total_predictions = 0
        self.start_time = time.time()
        
    def detect_from_camera(self, camera_index=0):
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Real-time Violence Detection Started")
        print("Press 'q' to quit, 's' to show statistics")
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera.")
                break
            
            frame_count += 1
            
            # Resize frame to model input size (224x224)
            resized_frame = cv2.resize(frame, (224, 224))
            self.frame_buffer.append(resized_frame)
            
            result = None
            is_violence = False
            confidence = 0.0
            
            # Make prediction when buffer is full
            if len(self.frame_buffer) == self.clip_size:
                try:
                    # Convert deque to list for model input
                    clip = list(self.frame_buffer)
                    result = self.model.classify(clip)
                    
                    is_violence = result['label'] == 'Violence'
                    confidence = result['score'] / 100.0
                    
                    self.total_predictions += 1
                    if is_violence:
                        self.violence_count += 1
                        
                except Exception as e:
                    print(f"Prediction error: {e}")
                    result = {'label': 'Error', 'score': 0}
            
            # Display information on frame
            color = (0, 0, 255) if is_violence else (0, 255, 0)
            status = result['label'] if result else "Loading..."
            
            # Add text overlay
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            if result:
                cv2.putText(frame, f"Confidence: {result['score']:.1f}%", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show buffer status
            buffer_status = f"Buffer: {len(self.frame_buffer)}/{self.clip_size}"
            cv2.putText(frame, buffer_status, 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add warning box if violence detected
            if is_violence:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 5)
                cv2.putText(frame, "WARNING!", 
                           (frame.shape[1]//2 - 100, frame.shape[0]//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            
            # Display frame
            cv2.imshow('Violence Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.show_statistics()
        
        # Show final statistics
        self.show_final_statistics()
        
        cap.release()
        cv2.destroyAllWindows()
    
    def show_statistics(self):
        elapsed_time = time.time() - self.start_time
        if self.total_predictions > 0:
            violence_percentage = (self.violence_count / self.total_predictions) * 100
            print(f"\n--- Current Statistics ---")
            print(f"Runtime: {elapsed_time:.1f} seconds")
            print(f"Total predictions: {self.total_predictions}")
            print(f"Violence detected: {self.violence_count} times")
            print(f"Violence percentage: {violence_percentage:.2f}%")
            print("-------------------------\n")
    
    def show_final_statistics(self):
        elapsed_time = time.time() - self.start_time
        print(f"\n--- Final Statistics ---")
        print(f"Total runtime: {elapsed_time:.1f} seconds")
        print(f"Total predictions: {self.total_predictions}")
        print(f"Violence detected: {self.violence_count} times")
        if self.total_predictions > 0:
            violence_percentage = (self.violence_count / self.total_predictions) * 100
            print(f"Violence percentage: {violence_percentage:.2f}%")
        print("------------------------")

def main():
    detector = SimpleCameraDetector()
    detector.detect_from_camera()

if __name__ == "__main__":
    main()