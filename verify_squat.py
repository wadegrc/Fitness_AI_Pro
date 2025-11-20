import cv2
import time
import os
from utils.pose_detector import PoseDetector
from processors.squat_analyzer import SquatAnalyzer
from utils.visualizer import Visualizer

def verify():
    video_path = r'C:\Users\Administrator\Downloads\MicrosoftEdgeDropFiles\Default\SVID_20251120_212508_1.mp4'
    
    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Failed to open video")
        return

    detector = PoseDetector()
    analyzer = SquatAnalyzer()
    
    frame_count = 0
    max_frames = 50 # Process 50 frames
    
    output_dir = r'C:\Users\Administrator\.gemini\antigravity\brain\71d41d80-5fe9-40eb-a6c1-d3d645e237b1'
    
    print("Starting verification...")
    
    while frame_count < max_frames:
        success, img = cap.read()
        if not success:
            break
            
        img, results = detector.find_pose(img, draw=False)
        landmarks = detector.get_positions(img, draw=False)
        
        if landmarks:
            metrics = analyzer.process(landmarks)
            img = Visualizer.draw_overlay(img, metrics, landmarks)
            
            if frame_count % 10 == 0:
                print(f"Frame {frame_count}: State={metrics['current_state']}, Knee={int(metrics['knee_angle'])}, Back={int(metrics['back_angle'])}, Feedback='{metrics['feedback_text']}'")
                
            # Save the 30th frame to check visualization
            if frame_count == 30:
                cv2.imwrite(os.path.join(output_dir, 'verification_frame.jpg'), img)
                print("Saved verification_frame.jpg")
                
        frame_count += 1
        
    cap.release()
    print("Verification complete.")

if __name__ == "__main__":
    verify()
