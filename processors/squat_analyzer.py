from typing import Dict, List, Tuple, Any
from utils.geometry import Geometry, EMAFilter
import mediapipe as mp
from collections import deque

class SquatAnalyzer:
    def __init__(self):
        self.previous_state = "Standing"
        self.current_state = "Standing"
        self.squat_count = 0
        self.min_squat_angle = 100 # Threshold for squat
        self.standing_angle = 160 # Threshold for standing
        self.angle_filter = EMAFilter(alpha=0.5) # Initialize smoothing filter
        
        # Bar path tracking
        self.bar_path = deque(maxlen=50)
        self.bar_path_threshold = 0.05  # 5% of image width for stability
        
        # Hip-drive timing check
        self.bottom_back_angle = None
        self.hip_drive_threshold = 10  # Degrees - if back angle decreases by this much, hips shooting up

    def calculate_back_angle(self, shoulder: List[float], hip: List[float]) -> float:
        """
        Calculates the angle of the back relative to the vertical axis.
        0 degrees = upright, 90 degrees = horizontal.
        """
        # Vector from hip to shoulder
        dy = shoulder[1] - hip[1]
        dx = shoulder[0] - hip[0]
        
        # Calculate angle with vertical (y-axis)
        # atan2(dx, -dy) gives angle from positive y-axis (up)
        # We want deviation from vertical.
        # If upright, dx=0, dy=-1 (shoulder above hip). atan2(0, 1) = 0.
        # Note: y increases downwards in image coords.
        # Shoulder y < Hip y. dy is negative.
        
        import math
        # Angle relative to vertical (-y axis in image coords)
        angle_rad = math.atan2(abs(dx), abs(dy))
        angle_deg = math.degrees(angle_rad)
        return angle_deg

    def process(self, landmarks: List[List[float]]) -> Dict[str, Any]:
        """
        Process landmarks to analyze squat.
        landmarks: List of [id, cx, cy, x, y]
        """
        # MediaPipe landmarks
        # 11: Left Shoulder
        # 23: Left Hip
        # 25: Left Knee
        # 27: Left Ankle
        # 29: Left Heel
        
        try:
            # Extract landmarks (using normalized coords x, y at indices 3, 4)
            # But existing geometry uses [x, y] list. 
            # Let's extract [x, y] for normalized calculation
            
            left_shoulder = next((lm[3:5] for lm in landmarks if lm[0] == 11), None)
            left_hip = next((lm[3:5] for lm in landmarks if lm[0] == 23), None)
            left_knee = next((lm[3:5] for lm in landmarks if lm[0] == 25), None)
            left_ankle = next((lm[3:5] for lm in landmarks if lm[0] == 27), None)
            left_heel = next((lm[3:5] for lm in landmarks if lm[0] == 29), None)
            
            if not left_hip or not left_knee or not left_ankle or not left_shoulder:
                return {
                    "knee_angle": 0,
                    "back_angle": 0,
                    "current_state": "Unknown",
                    "feedback_text": "",
                    "completion_percentage": 0
                }

            # Calculate Knee Angle
            # Geometry.calculate_angle expects lists of coords.
            knee_angle = Geometry.calculate_angle(left_hip, left_knee, left_ankle)
            smoothed_knee_angle = self.angle_filter.filter(knee_angle)
            
            # Calculate Back Angle
            back_angle = self.calculate_back_angle(left_shoulder, left_hip)
            
            # Track Bar Path - mid shoulder position
            # For better bar tracking, use both shoulders
            right_shoulder = next((lm[3:5] for lm in landmarks if lm[0] == 12), None)
            if left_shoulder and right_shoulder:
                mid_shoulder_x = (left_shoulder[0] + right_shoulder[0]) / 2
                mid_shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
            else:
                # Fallback to left shoulder
                mid_shoulder_x = left_shoulder[0]
                mid_shoulder_y = left_shoulder[1]
            
            # Add to bar path
            self.bar_path.append((mid_shoulder_x, mid_shoulder_y))
            
            # Determine state
            prev_state = self.current_state
            if smoothed_knee_angle < self.min_squat_angle:
                self.current_state = "Squatting"
                # Store back angle at bottom
                self.bottom_back_angle = back_angle
            elif smoothed_knee_angle > self.standing_angle:
                self.current_state = "Standing"
                # Reset bottom back angle when standing
                self.bottom_back_angle = None
            else:
                # Transitioning - check if going up
                if prev_state == "Squatting":
                    self.current_state = "UP"
                
            # Feedback Logic
            feedback_list = []
            
            # Check 1: Bar Path Stability
            if len(self.bar_path) >= 10:
                x_coords = [p[0] for p in self.bar_path]
                x_variance = max(x_coords) - min(x_coords)
                if x_variance > self.bar_path_threshold:
                    feedback_list.append("Unstable Bar Path")
            
            # Check 2: Torso Lean
            if self.current_state == "Squatting" and back_angle > 50:
                feedback_list.append("Lean Less")
            
            # Check 3: Hip Drive Sequencing
            if self.current_state == "UP" and self.bottom_back_angle is not None:
                # If back angle decreases (becomes more horizontal) during ascent, hips shooting up
                angle_change = self.bottom_back_angle - back_angle
                if angle_change > self.hip_drive_threshold:
                    feedback_list.append("Hips Shooting Up")
            
            # Combine feedback
            feedback = " | ".join(feedback_list)
            
            return {
                "knee_angle": smoothed_knee_angle,
                "back_angle": back_angle,
                "current_state": self.current_state,
                "feedback_text": feedback,
                "completion_percentage": 0,
                "bar_path": list(self.bar_path),  # Pass bar path for visualization
                "bar_stable": x_variance <= self.bar_path_threshold if len(self.bar_path) >= 10 else True
            }
            
        except Exception as e:
            print(f"Error in processing: {e}")
            return {
                "knee_angle": 0,
                "back_angle": 0,
                "current_state": "Error",
                "feedback_text": str(e),
                "completion_percentage": 0
            }
