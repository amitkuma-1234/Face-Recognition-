# Face Recognition using CNN (PyTorch)

A simple Face Recognition project built using Convolutional Neural Network (CNN) and PyTorch.

This project is designed for beginners to understand how Face Recognition works using CNN, embeddings, and webcam prediction.

---

## Features

- Face Recognition using CNN
- Train your own dataset
- Create Face Embeddings
- Predict Person Name
- Live Webcam Recognition
- Beginner Friendly
- Built with PyTorch

---

## Project Structure

```
Face_Recognition/
│
├── dataset/
│   ├── train/
│   ├── val/
│   └── test/
│
├── model.py
├── train.py
├── create_embeddings.py
├── predict.py
├── webcam.py
├── requirements.txt
└── README.md
```

---

## Dataset Structure

```
dataset/
│
├── train/
│   ├── Person_1/
│   ├── Person_2/
│   └── ...
│
├── val/
│   ├── Person_1/
│   ├── Person_2/
│   └── ...
│
└── test/
    ├── Person_1/
    ├── Person_2/
    └── ...
```

Each folder represents one person.

Example:

```
Person_1
Person_2
Person_3
```

---

## Install Requirements

```bash
pip install -r requirements.txt
```

---

## Step 1 : Train Model

```bash
python train.py
```

Output:

```
face_model.pth
```

---

## Step 2 : Create Embeddings

```bash
python create_embeddings.py
```

Output:

```
embeddings.pkl
```

---

## Step 3 : Predict Face

```bash
python predict.py
```

Enter image path:

```
dataset/test/Person_1/image1.jpg
```

Output:

```
Recognized Person : Person_1
```

---

## Step 4 : Live Face Recognition

```bash
python webcam.py
```

Press **Q** to close the webcam.

---

## Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Pillow

---

## Workflow

```
Dataset
   │
   ▼
Train CNN
   │
   ▼
Save Model
   │
   ▼
Create Embeddings
   │
   ▼
Predict Face
   │
   ▼
Live Webcam Recognition
```

---

## Future Improvements

- FaceNet
- ArcFace
- Siamese Network
- Cosine Similarity
- Real-time Face Detection using YOLO
- Better Recognition Accuracy

---

## Author

Amit Kumawat

B.Tech Computer Science Engineering

AI | Machine Learning | Deep Learning