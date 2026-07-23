# Finger Distance Measurement

A computer vision project that measures the real-world distance (in cm)
between the index fingertips of two hands, using a webcam.

## How it works
- Uses **MediaPipe** to detect hand landmarks in real time
- Calculates the pixel distance between the index fingertips of both hands
- User calibrates the system once using a known reference length (e.g. a ruler)
- Converts pixel distance to centimeters using the calibration ratio

## Technologies
- Python
- OpenCV
- MediaPipe

## Usage
1. Run `kamera.py`
2. Show both index fingers to the camera
3. Enter a known reference length (in cm or m) and press ENTER to calibrate
4. Real-time distance measurement will appear on screen
5. Press `r` to recalibrate, `q` to quit
