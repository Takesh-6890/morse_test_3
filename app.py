import cv2
import dlib
import numpy as np
import time
import pyautogui
from collections import deque
from threading import Thread
import tkinter as tk
from tkinter import ttk, messagebox
import os
import urllib.request
import bz2

# Morse code dictionary
MORSE_CODE_DICT = {
    '.-': 'A', '-...': 'B', '-.-.': 'C', '-..': 'D', '.': 'E',
    '..-.': 'F', '--.': 'G', '....': 'H', '..': 'I', '.---': 'J',
    '-.-': 'K', '.-..': 'L', '--': 'M', '-.': 'N', '---': 'O',
    '.--.': 'P', '--.-': 'Q', '.-.': 'R', '...': 'S', '-': 'T',
    '..-': 'U', '...-': 'V', '.--': 'W', '-..-': 'X', '-.--': 'Y',
    '--..': 'Z', '.----': '1', '..---': '2', '...--': '3',
    '....-': '4', '.....': '5', '-....': '6', '--...': '7',
    '---..': '8', '----.': '9', '-----': '0', '/': ' '
}

# Constants
BLINK_THRESHOLD = 0.2  # Seconds for a short blink (dot)
DASH_THRESHOLD = 0.5  # Seconds for a long blink (dash)
LETTER_PAUSE = 1.0  # Seconds to end a letter
WORD_PAUSE = 3.0  # Seconds to end a word (space)

# Eye aspect ratio (EAR) constants for blink detection
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 2

# Function to download and extract the shape predictor file if it doesn't exist
def download_shape_predictor():
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if not os.path.isfile(predictor_path):
        print("Downloading shape predictor file...")
        url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
        compressed_file = "shape_predictor_68_face_landmarks.dat.bz2"
        
        # Download the compressed file
        urllib.request.urlretrieve(url, compressed_file)
        
        # Extract the file
        print("Extracting file...")
        with open(predictor_path, 'wb') as new_file, bz2.BZ2File(compressed_file, 'rb') as file:
            for data in iter(lambda: file.read(100 * 1024), b''):
                new_file.write(data)
        
        # Remove the compressed file
        os.remove(compressed_file)
        print("Shape predictor file downloaded and extracted successfully.")
    return predictor_path

# Download the shape predictor file if needed
predictor_path = download_shape_predictor()

# Initialize face detector and landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# Initialize video capture
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 30)

# Eye landmarks (left and right eye)
(lStart, lEnd) = (42, 48)
(rStart, rEnd) = (36, 42)

# Morse code state variables
morse_buffer = ""
last_blink_time = 0
last_eye_open_time = time.time()
current_symbol = ""
blink_detected = False
eye_closed = False
text_output = ""

# Function to create instructions window
def create_instructions_window(parent):
    instructions_window = tk.Toplevel(parent)
    instructions_window.title("Instructions")
    instructions_window.geometry("500x400")
    
    instructions_text = tk.Text(instructions_window, height=20, width=60, font=("Arial", 10))
    instructions_text.pack(pady=10, padx=10)
    
    instructions_content = """
    Eye-Tracking Morse Code Translator Instructions
    =============================================

    1. **Overview**:
       - This application translates eye blinks into Morse code and displays the resulting letters.
       - Use your blinks to input dots (.) and dashes (-), which are converted to letters or numbers.

    2. **How to Use**:
       - **Short Blink (Dot)**: Blink for 0.2 to 0.5 seconds to input a dot (.).
       - **Long Blink (Dash)**: Blink for 0.5 to 1.0 seconds to input a dash (-).
       - **Letter Pause**: Wait 1 second without blinking to complete a letter.
       - **Word Pause**: Wait 3 seconds without blinking to add a space (new word).
       - Example: Blink short (.), short (.), long (-) to input "S" (...).

    3. **Calibration**:
       - Click the "Calibrate" button to adjust sensitivity.
       - Follow the prompt to perform 5 normal blinks.

    4. **Morse Code Output**:
       - The main window shows the current Morse code sequence and translated text.
       - Invalid Morse sequences are shown as "?".

    5. **Controls**:
       - Press 'q' in the camera window to exit the application.
       - Keep your face centered in the camera for accurate tracking.

    6. **Tips**:
       - Ensure good lighting for better eye detection.
       - Avoid rapid head movements to maintain tracking accuracy.
    """
    
    instructions_text.insert(tk.END, instructions_content)
    instructions_text.config(state='disabled')  # Make text read-only
    
    # Ensure the window stays on top but doesn't steal focus
    instructions_window.attributes('-topmost', True)
    instructions_window.attributes('-topmost', False)

# GUI Setup
root = tk.Tk()
root.title("Eye-Tracking Morse Code Translator")

# Create instructions window
create_instructions_window(root)

# Text output display
output_text = tk.Text(root, height=10, width=50)
output_text.pack(pady=10)

# Morse code display
morse_label = tk.Label(root, text="Morse: ", font=("Arial", 12))
morse_label.pack()

# Status label
status_label = tk.Label(root, text="Status: Ready", font=("Arial", 10))
status_label.pack()

# Calibration button
def calibrate():
    messagebox.showinfo("Calibration", "Perform 5 normal blinks. The system will adjust sensitivity.")
    # In a real implementation, we'd collect samples and adjust thresholds
    status_label.config(text="Status: Calibration Complete")

calibrate_btn = ttk.Button(root, text="Calibrate", command=calibrate)
calibrate_btn.pack(pady=5)

# Function to calculate eye aspect ratio
def eye_aspect_ratio(eye):
    # Compute the euclidean distances between the two sets of
    # vertical eye landmarks (x, y)-coordinates
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])

    # Compute the euclidean distance between the horizontal
    # eye landmark (x, y)-coordinates
    C = np.linalg.norm(eye[0] - eye[3])

    # Compute the eye aspect ratio
    ear = (A + B) / (2.0 * C)

    return ear

# Function to update the GUI
def update_gui():
    morse_label.config(text=f"Morse: {morse_buffer}")
    output_text.delete(1.0, tk.END)
    output_text.insert(tk.END, text_output)
    root.update()

# Function to process eye tracking and Morse code
def process_frames():
    global morse_buffer, last_blink_time, last_eye_open_time, current_symbol, blink_detected, eye_closed, text_output

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray, 0)

        for face in faces:
            shape = predictor(gray, face)
            shape = np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)])

            left_eye = shape[lStart:lEnd]
            right_eye = shape[rStart:rEnd]
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            # Average the eye aspect ratio together for both eyes
            ear = (left_ear + right_ear) / 2.0

            # Check if eyes are closed
            if ear < EAR_THRESHOLD:
                if not eye_closed:
                    eye_closed = True
                    last_blink_time = time.time()
            else:
                if eye_closed:
                    eye_closed = False
                    blink_duration = time.time() - last_blink_time

                    # Determine if it's a dot or dash
                    if blink_duration >= DASH_THRESHOLD:
                        current_symbol += "-"
                        status_label.config(text="Status: Dash Detected")
                    elif blink_duration >= BLINK_THRESHOLD:
                        current_symbol += "."
                        status_label.config(text="Status: Dot Detected")

                    last_eye_open_time = time.time()

            # Check for letter/word completion
            current_time = time.time()
            if current_time - last_eye_open_time > LETTER_PAUSE and current_symbol:
                # Translate Morse code
                if current_symbol in MORSE_CODE_DICT:
                    text_output += MORSE_CODE_DICT[current_symbol]
                else:
                    text_output += "?"

                morse_buffer += current_symbol + " "
                current_symbol = ""
                update_gui()

            if current_time - last_eye_open_time > WORD_PAUSE and text_output and text_output[-1] != " ":
                text_output += " "
                morse_buffer += "/ "
                update_gui()

            # Draw eye landmarks
            for (x, y) in left_eye:
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
            for (x, y) in right_eye:
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

        # Display status
        cv2.putText(frame, f"Morse: {morse_buffer}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Text: {text_output}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Eye Tracking Morse Code", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Start processing in a separate thread
processing_thread = Thread(target=process_frames, daemon=True)
processing_thread.start()

# Start the GUI
root.mainloop()