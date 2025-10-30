import cv2
import sys
import os
import threading
import time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model.model import ViolenceModel
from collections import deque

class FastVideoDetector:
    def __init__(self):
        print("Loading violence detection model...")
        self.model = ViolenceModel(clip_size=64, memory=3, threshold=60, frame_dims=(224,224,3))
        print("Model loaded successfully!")
        
        self.clip_size = 64
        self.frame_buffer = deque(maxlen=self.clip_size)
        self.current_result = {'label': 'Loading...', 'score': 0}
        self.is_predicting = False
        
    def predict_async(self, clip):
        if self.is_predicting:
            return
        
        def predict():
            self.is_predicting = True
            try:
                result = self.model.classify(clip)
                self.current_result = result
            except Exception as e:
                print(f"Prediction error: {e}")
            finally:
                self.is_predicting = False
        
        thread = threading.Thread(target=predict)
        thread.daemon = True
        thread.start()
        
    def detect_from_video(self, video_path):
        if not os.path.exists(video_path):
            print(f"Error: Video file '{video_path}' not found.")
            return
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file.")
            return
        
        # Get video FPS for proper playback speed
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_delay = int(1000 / fps)
        
        print(f"Processing video: {video_path} (FPS: {fps})")
        print("Press 'q' to quit, SPACE to pause/resume")
        
        frame_count = 0
        violence_count = 0
        total_predictions = 0
        prediction_interval = 15  # Predict every 15 frames for speed
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                resized_frame = cv2.resize(frame, (224, 224))
                self.frame_buffer.append(resized_frame)
                
                # Only predict every N frames and when buffer is full
                if (len(self.frame_buffer) == self.clip_size and 
                    frame_count % prediction_interval == 0 and 
                    not self.is_predicting):
                    
                    clip = list(self.frame_buffer)
                    self.predict_async(clip)
                    total_predictions += 1
            
            # Display current result
            result = self.current_result
            is_violence = result['label'] == 'Violence'
            
            color = (0, 0, 255) if is_violence else (0, 255, 0)
            status = "PREDICTING..." if self.is_predicting else result['label']
            
            if paused:
                cv2.putText(frame, "PAUSED", (10, frame.shape[0] - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            cv2.putText(frame, f"{status} ({result['score']:.1f}%)", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"Frame: {frame_count} | FPS: {fps:.1f}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if is_violence and not paused:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 5)
                violence_count += 1
            
            cv2.imshow('Fast Video Violence Detection', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):  # Space bar to pause/resume
                paused = not paused
            
            # Control playback speed only when not paused
            if not paused:
                time.sleep(max(0.001, frame_delay / 1000.0))
        
        # Summary
        if total_predictions > 0:
            violence_percentage = (violence_count / frame_count) * 100
            print(f"\nVideo Analysis Complete:")
            print(f"Total frames: {frame_count}")
            print(f"Total predictions: {total_predictions}")
            print(f"Violence frames: {violence_count}")
            print(f"Violence percentage: {violence_percentage:.2f}%")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    if len(sys.argv) != 2:
        print("Usage: python fast_video_detection.py <video_path>")
        print("Example: python fast_video_detection.py test_video.mp4")
        return
    
    video_path = sys.argv[1]
    detector = FastVideoDetector()
    detector.detect_from_video(video_path)

if __name__ == "__main__":
    main()