
# SignSense 🤟
### Real-Time American Sign Language (ASL) to Text Translator

SignSense is a computer vision and deep learning-based application that recognizes American Sign Language (ASL) hand gestures through a webcam and converts them into readable text in real time.

The system recognizes alphabet gestures from A–Z and supports special gestures such as Space and Delete, allowing users to build words and sentences without requiring any additional hardware.

## ✨ Features

- Real-time hand gesture recognition using a webcam.
- Recognition of all 26 ASL alphabet signs (A–Z).
- Special gesture support for Space and Delete.
- Word and sentence formation.
- MediaPipe-based hand detection and tracking.
- CNN-based image classification.
- Confidence threshold filtering to improve recognition reliability.
- 3-second gesture holding mechanism to confirm detected letters.
- Keyboard controls to clear words and sentences.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| TensorFlow / Keras | CNN model and prediction |
| OpenCV | Webcam access and image processing |
| MediaPipe | Hand detection and tracking |
| NumPy | Numerical operations |

## ⚙️ How It Works

1. The webcam captures live video.
2. MediaPipe detects and tracks the user's hand.
3. The hand region is processed and prepared as a 64 × 64 RGB image.
4. The trained CNN model predicts the corresponding ASL gesture.
5. A confidence threshold filters uncertain predictions.
6. The detected gesture must remain stable for 3 seconds.
7. Confirmed letters are added to the current word.
8. Special gestures such as Space and Delete help form and edit sentences.

## 🧠 Model Information

- Model: Convolutional Neural Network (CNN)
- Input Shape: 64 × 64 × 3
- Output Classes: 29
- Classes: A–Z, Delete, Nothing, Space
- Confidence Threshold: 70%
- Gesture Confirmation Time: 3 seconds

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

### 1. Clone the repository

```bash
git clone https://github.com/arifansarii/SignSense.git
cd SignSense
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Run the application

```bash
python final.py
```

Make sure your webcam is connected and accessible.

## ⌨️ Keyboard Controls

| Key | Action |
|---|---|
| Q | Quit application |
| C | Clear current word |
| S | Clear full sentence |

## 📌 Requirements

- Python environment compatible with the listed dependencies.
- Webcam.
- Internet connection for initial dependency installation.

## ⚠️ Limitations

- Designed for American Sign Language alphabet recognition, not full sign-language translation.
- Recognition performance can vary with lighting, camera quality, hand positioning, and background conditions.
- The application currently recognizes static alphabet gestures rather than complete dynamic signs.

## 🔮 Future Improvements

- Support for dynamic ASL gestures.
- Improved recognition accuracy and robustness.
- Sentence prediction and language processing.
- User-friendly graphical interface.
- Support for additional sign languages.

## 👨‍💻 Author

**Arif Ansari**

Computer Science & Engineering (AI & ML)

[GitHub Profile](https://github.com/arifansarii)

---

⭐ If you find this project interesting, consider giving it a star!
