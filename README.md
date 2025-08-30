FocusTrack is a real-time student attention monitoring system designed to track engagement during online learning sessions. It uses the power of Mediapipe’s Face Mesh to detect facial landmarks, calculating the Eye Aspect Ratio (EAR) and Mouth Aspect Ratio (MAR) to determine if a student is attentive, distracted, or even snoring. This system logs these activities and provides detailed insights into a student’s focus throughout the session.

Key Features

Real-Time Attention Monitoring: Tracks eye closure, head pose, and mouth movements to detect signs of attentiveness or distraction.

Snoring Detection: Identifies mouth opening and breathing patterns to detect snoring as an indicator of disengagement.

Activity Logging: Tracks time spent in various states (attentive, distracted, snoring, no face detected) and logs them for later review.

Attention Score: Provides a percentage score representing the student’s attention level during the session.

Dynamic Threshold Adjustments: Adjust thresholds for detecting attention states, ensuring flexibility for different use cases.

Session Summary: Generates a comprehensive session log detailing time spent in each state, useful for educators or administrators.

How It Works

The system uses the Mediapipe Face Mesh to capture facial landmarks. By calculating the EAR and MAR, the program identifies whether a student is attentive, distracted, or snoring. If a student is distracted or the face is not detected, these states are logged. The program also tracks the duration of each activity and provides detailed logs and session summaries.

How to Run the Project

Clone the Repository

git clone https://github.com/yourusername/FocusTrack.git
cd FocusTrack


Install Dependencies

Make sure you have Python 3.x installed. Then, install the required libraries:

pip install -r requirements.txt


You may need to install OpenCV and Mediapipe manually if they are not included in the requirements.txt.
