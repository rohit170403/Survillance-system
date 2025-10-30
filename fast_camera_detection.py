import cv2
import sys
import os
import threading
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.model import ViolenceModel
from collections import deque

class FastCameraDetector:
    def __init__(self):
        print("Loading violence detection model...")
        self.model = ViolenceModel(clip_size=64, memory=3, threshold=60, frame_dims=(224,224,3))
        print("Model loaded successfully!")
        
        self.clip_size = 64
        self.frame_buffer = deque(maxlen=self.clip_size)
        self.current_result = {'label': 'Loading...', 'score': 0}
        self.is_predicting = False
        
        # Statistics
        self.violence_count = 0
        self.total_predictions = 0
        self.start_time = time.time()
        
    def predict_async(self, clip):
        if self.is_predicting:
            return
        
        def predict():
            self.is_predicting = True
            try:
                result = self.model.classify(clip)
                self.current_result = result
                self.total_predictions += 1
                if result['label'] == 'Violence':
                    self.violence_count += 1
            except Exception as e:
                print(f"Prediction error: {e}")
            finally:
                self.is_predicting = False
        
        thread = threading.Thread(target=predict)
        thread.daemon = True
        thread.start()
        
    def detect_from_camera(self, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return
        
        # Set camera properties for better performance
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Fast Real-time Violence Detection Started")
        print("Press 'q' to quit, 's' to show statistics")
        
        frame_count = 0
        prediction_interval = 10  # Predict every 10 frames for real-time speed
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame from camera.")
                break
            
            frame_count += 1
            
            # Add frame to buffer
            resized_frame = cv2.resize(frame, (224, 224))
            self.frame_buffer.append(resized_frame)
            
            # Make prediction every N frames when buffer is full
            if (len(self.frame_buffer) == self.clip_size and 
                frame_count % prediction_interval == 0 and 
                not self.is_predicting):
                
                clip = list(self.frame_buffer)
                self.predict_async(clip)
            
            # Display current result
            result = self.current_result
            is_violence = result['label'] == 'Violence'
            
            color = (0, 0, 255) if is_violence else (0, 255, 0)
            status = "PREDICTING..." if self.is_predicting else result['label']
            
            # Add text overlay
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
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
            cv2.imshow('Fast Real-time Violence Detection', frame)
            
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
    detector = FastCameraDetector()
    detector.detect_from_camera()

if __name__ == "__main__":
    main()