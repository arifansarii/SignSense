# SignSense 🤟
### Real-Time American Sign Language (ASL) to Text Translator

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

SignSense is a computer vision and deep learning-based application that recognizes American Sign Language (ASL) hand gestures through a webcam and converts them into readable text in real time.

The application recognizes all 26 alphabet gestures (A–Z), along with special gestures such as Space and Delete, enabling users to form words and sentences without requiring any additional hardware.

## ✨ Features

- Real-time ASL hand gesture recognition using a webcam.
- Recognition of all 26 alphabet signs (A–Z).
- Special gesture recognition for Space and Delete.
- Real-time word and sentence formation.
- Hand detection and tracking using MediaPipe.
- CNN-based gesture classification using TensorFlow/Keras.
- Confidence threshold filtering for prediction reliability.
- 3-second gesture holding mechanism to confirm detected letters.
- Keyboard controls for clearing words and sentences.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| TensorFlow / Keras | Deep learning model and predictions |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and tracking |
| NumPy | Numerical operations |

## ⚙️ How It Works

SignSense follows a computer vision-based recognition pipeline:

1. **Video Capture:** The webcam captures live video frames.
2. **Hand Detection:** MediaPipe detects and tracks the user's hand.
3. **Image Processing:** The detected hand region is cropped and resized to 64 × 64 RGB.
4. **Gesture Classification:** The trained CNN model predicts the corresponding ASL gesture.
5. **Confidence Filtering:** Predictions below the 70% confidence threshold are filtered.
6. **Gesture Confirmation:** The detected gesture must remain stable for 3 seconds.
7. **Text Formation:** Confirmed letters are added to the current word.
8. **Sentence Formation:** Space and Delete gestures help build and edit sentences.

## 🧠 Model Information

| Parameter | Details |
|---|---|
| Model Architecture | Convolutional Neural Network (CNN) |
| Framework | TensorFlow / Keras |
| Input Shape | 64 × 64 × 3 |
| Output Classes | 29 |
| Classes | A–Z, Delete, Nothing, Space |
| Confidence Threshold | 70% |
| Gesture Confirmation Time | 3 seconds |

## 📁 Project Structure

```text
SignSense/
│
├── final.py
├── asl_model.keras
├── asl_classes.txt
├── hand_landmarker.task
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation & Setup

Follow these steps to run SignSense locally.

### 1. Clone the Repository

```bash
git clone https://github.com/arifansarii/SignSense.git
cd SignSense
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the Application

```bash
python final.py
```

Make sure your webcam is connected and accessible before starting the application.

## ⌨️ Keyboard Controls

| Key | Action |
|---|---|
| Q | Quit the application |
| C | Clear the current word |
| S | Clear the full sentence |

## 📋 Requirements

- Python environment compatible with the listed dependencies.
- Webcam.
- Internet connection for initial dependency installation.

## ⚠️ Limitations

- Currently designed for ASL alphabet recognition rather than complete sign language translation.
- Recognizes static alphabet gestures, not complete dynamic ASL signs.
- Recognition performance may vary depending on lighting conditions, camera quality, hand positioning, and background.

## 🔮 Future Improvements

- Support for dynamic ASL gesture recognition.
- Improved recognition accuracy and robustness.
- Sentence prediction and natural language processing.
- Development of a user-friendly graphical interface.
- Support for additional sign languages.

## 👨‍💻 Author

**Arif Ansari**

Computer Science & Engineering (AI & ML)

[GitHub Profile](https://github.com/arifansarii)

---

⭐ If you find this project interesting, consider giving the repository a star!