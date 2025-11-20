import cv2
import numpy as np
from typing import Dict, Any, List, Tuple

class Visualizer:
    @staticmethod
    def draw_bar_path(img: Any, bar_path: List[Tuple[float, float]], is_stable: bool = True) -> Any:
        """
        Draws the bar path (mid-shoulder trajectory) on the image.
        
        Args:
            img: The image to draw on
            bar_path: List of (x, y) normalized coordinates (0.0 to 1.0)
            is_stable: Whether the bar path is stable or not
        """
        if len(bar_path) < 2:
            return img
        
        h, w, c = img.shape
        
        # Convert normalized coords to pixel coords
        pixel_path = [(int(x * w), int(y * h)) for x, y in bar_path]
        
        # Choose color based on stability
        color = (0, 255, 0) if is_stable else (0, 0, 255)  # Green if stable, Red if unstable
        
        # Draw lines connecting the points with gradient effect
        num_points = len(pixel_path)
        for i in range(len(pixel_path) - 1):
            # Calculate alpha (transparency/intensity) - fade older points
            alpha = (i + 1) / num_points
            # Interpolate color intensity
            current_color = tuple(int(c * alpha) for c in color)
            
            # Draw line segment
            cv2.line(img, pixel_path[i], pixel_path[i + 1], current_color, 3)
        
        # Draw most recent point as a filled circle
        if pixel_path:
            cv2.circle(img, pixel_path[-1], 8, color, cv2.FILLED)
            
        return img
    
    @staticmethod
    def draw_overlay(img: Any, metrics: Dict[str, Any], landmarks: list) -> Any:
        """
        Draws the overlay on the image.
        """
        knee_angle = metrics.get("knee_angle", 0)
        back_angle = metrics.get("back_angle", 0)
        state = metrics.get("current_state", "Unknown")
        feedback = metrics.get("feedback_text", "")
        bar_path = metrics.get("bar_path", [])
        bar_stable = metrics.get("bar_stable", True)
        
        # Get coordinates for display (using Left side: 11, 23, 25, 27)
        # landmarks: [id, cx, cy, x, y]
        left_shoulder = next((lm for lm in landmarks if lm[0] == 11), None)
        left_hip = next((lm for lm in landmarks if lm[0] == 23), None)
        left_knee = next((lm for lm in landmarks if lm[0] == 25), None)
        left_ankle = next((lm for lm in landmarks if lm[0] == 27), None)
        
        # Draw bar path first (so it appears behind skeleton)
        if bar_path:
            img = Visualizer.draw_bar_path(img, bar_path, bar_stable)
        
        if left_hip and left_knee and left_ankle:
            # Draw connection lines
            cv2.line(img, (left_hip[1], left_hip[2]), (left_knee[1], left_knee[2]), (255, 255, 255), 3)
            cv2.line(img, (left_knee[1], left_knee[2]), (left_ankle[1], left_ankle[2]), (255, 255, 255), 3)
            
            # Draw joints
            cv2.circle(img, (left_hip[1], left_hip[2]), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (left_knee[1], left_knee[2]), 10, (0, 0, 255), cv2.FILLED)
            cv2.circle(img, (left_ankle[1], left_ankle[2]), 10, (0, 0, 255), cv2.FILLED)
            
            # Display knee angle near knee
            cv2.putText(img, str(int(knee_angle)), (left_knee[1] + 10, left_knee[2]), 
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        if left_shoulder and left_hip:
            # Draw Shoulder-Hip line
            cv2.line(img, (left_shoulder[1], left_shoulder[2]), (left_hip[1], left_hip[2]), (255, 255, 0), 3)
            cv2.circle(img, (left_shoulder[1], left_shoulder[2]), 10, (0, 0, 255), cv2.FILLED)
            
            # Display back angle near hip
            cv2.putText(img, str(int(back_angle)), (left_hip[1] + 10, left_hip[2] - 20), 
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 0), 2)

        # Status Box
        cv2.rectangle(img, (0, 0), (300, 100), (0, 255, 0), cv2.FILLED)
        cv2.putText(img, f"State: {state}", (10, 30), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 0), 2)
        cv2.putText(img, f"Knee Angle: {int(knee_angle)}", (10, 60), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 0), 2)
        cv2.putText(img, f"Back Angle: {int(back_angle)}", (10, 90), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 0, 0), 2)
        
        # Feedback Display
        if feedback:
            # Centered text at top
            h, w, c = img.shape
            text_size = cv2.getTextSize(feedback, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(img, feedback, (text_x, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        
        return img
