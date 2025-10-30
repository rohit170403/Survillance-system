import cv2
import numpy as np
import tensorflow as tf
from collections import deque
import time

class RealTimeViolenceDetector:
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
        
        # Statistics
        self.violence_count = 0
        self.total_predictions = 0
        self.start_time = time.time()
        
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
    
    def detect_from_camera(self, camera_index=0):
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return
        
        # Set camera properties for better performance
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
            
            # Preprocess frame
            processed_frame = self.preprocess_frame(frame)
            self.frame_buffer.append(processed_frame)
            
            violence_prob = 0.0
            is_violence = False
            
            # Make prediction when buffer is full
            if len(self.frame_buffer) == self.sequence_length:
                violence_prob = self.predict_violence(list(self.frame_buffer))
                is_violence = violence_prob > 0.5
                
                self.total_predictions += 1
                if is_violence:
                    self.violence_count += 1
            
            # Display information on frame
            color = (0, 0, 255) if is_violence else (0, 255, 0)
            status = "VIOLENCE DETECTED!" if is_violence else "NORMAL"
            
            # Add text overlay
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Confidence: {violence_prob:.2f}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show buffer status
            buffer_status = f"Buffer: {len(self.frame_buffer)}/{self.sequence_length}"
            cv2.putText(frame, buffer_status, 
                       (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Add warning box if violence detected
            if is_violence:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 5)
                cv2.putText(frame, "WARNING!", 
                           (frame.shape[1]//2 - 100, frame.shape[0]//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            
            # Display frame
            cv2.imshow('Real-time Violence Detection', frame)
            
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
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time Violence Detection from Camera')
    parser.add_argument('--camera', '-c', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--model', '-m', default='model/violence_model.h5', help='Path to model file')
    
    args = parser.parse_args()
    
    # Create detector
    detector = RealTimeViolenceDetector(args.model)
    
    # Start real-time detection
    detector.detect_from_camera(args.camera)

if __name__ == "__main__":
    main()