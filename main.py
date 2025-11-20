import cv2
import time
from utils.pose_detector import PoseDetector
from processors.squat_analyzer import SquatAnalyzer
from utils.visualizer import Visualizer

def main():
    # Initialize video capture
    # Replace 'path/to/video.mp4' with 0 for webcam or actual file path
    video_path = 'C:\\Users\\Administrator\\Downloads\\MicrosoftEdgeDropFiles\\Default\\SVID_20251120_212508_1.mp4' 
    cap = cv2.VideoCapture(video_path)
    
    # If video load fails, try webcam
    if not cap.isOpened():
        print(f"Could not open video at {video_path}, trying webcam...")
        cap = cv2.VideoCapture(0)
        
    if not cap.isOpened():
        print("Could not open webcam either. Exiting.")
        return

    # Initialize modules
    detector = PoseDetector()
    analyzer = SquatAnalyzer()
    
    p_time = 0
    
    while True:
        success, img = cap.read()
        if not success:
            print("Video finished or failed to read.")
            break
            
        # 1. Detect Pose
        img, results = detector.find_pose(img, draw=False)
        
        # 2. Get Positions
        landmarks = detector.get_positions(img, draw=False)
        
        metrics = {}
        if landmarks:
            # 3. Analyze Squat
            metrics = analyzer.process(landmarks)
            
            # 4. Visualize
            img = Visualizer.draw_overlay(img, metrics, landmarks)
            
        # Calculate FPS
        c_time = time.time()
        fps = 1 / (c_time - p_time)
        p_time = c_time
        
        cv2.putText(img, f"FPS: {int(fps)}", (10, 100), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
        
        # Display
        cv2.imshow("AI Squat Analyzer", img)
        
        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
