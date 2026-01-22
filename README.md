# Breast Cancer Classification with PyTorch

This project implements a **Feedforward Neural Network (FNN)** using **PyTorch** to perform **binary classification** on the *Wisconsin Breast Cancer Dataset*.

The goal is to predict whether a tumor is **malignant (M)** or **benign (B)** using 30 numerical features extracted from cell nuclei.

---

## 📁 Project Structure

```
.
├── data/
│   └── data.csv          # Dataset (Breast Cancer Wisconsin)
├── src/
│   └── main.ipynb        # Training + evaluation notebook
├── README.md             # Project documentation
```

---

## 📊 Dataset

- **Samples:** 569
- **Features:** 30 numerical features
- **Target:** `diagnosis`
  - `M` → Malignant (1)
  - `B` → Benign (0)

The dataset is widely used for educational benchmarking in binary classification.

---

## 🧠 Model Architecture

A simple **Fully Connected Neural Network (FNN)**:

```
Input (30)
 → Linear(30 → 20)
 → ReLU
 → Linear(20 → 10)
 → ReLU
 → Linear(10 → 1)
```

- **Loss Function:** `BCEWithLogitsLoss`
- **Optimizer:** `Adamax`
- **Activation:** `ReLU`

---

## ⚙️ Training Details

- **Train/Test Split:** `sklearn.train_test_split`
- **Epochs:** 7000
- **Learning Rate:** 0.01
- **Device:** CPU / GPU (device-agnostic)
- **Progress Tracking:** `tqdm`

---

## 📈 Evaluation Metrics

| Metric            | Description                                   | Scores
| ----------------- | --------------------------------------------- |---------
| Training Loss     | BCE loss tracked across epochs                | 0.0654
| Test Accuracy     | Percentage of correct predictions on test set | 0.0459
| Sigmoid Output    | Probability scores (0–1)                      | 98.60
| Binary Prediction | Thresholded sigmoid output (≥ 0.5)            | 5.858

---

## ▶️ How to Run

1. Install dependencies:

```bash
pip install torch pandas scikit-learn matplotlib tqdm
```

2. Open and run the notebook:

```bash
jupyter notebook src/main.ipynb
```

---

## 🧪 Key Learning Outcomes

- Implementing neural networks from scratch in PyTorch
- Binary classification using `BCEWithLogitsLoss`
- Manual training and evaluation loops
- Device-agnostic model training
- Loss visualization and prediction thresholding

---

## ⚠️ Disclaimer

**This project is strictly for learning and educational purposes only.**\
It is **NOT** intended for real-world medical diagnosis, clinical use, or decision-making.

---

**Author:** Bhavesh Gaikwad\
**Framework:** PyTorch
**LinkedIn:** [Bhavesh Gaikwad](www.linkedin.com/in/bhavesh-gaikwad-663a34257)

