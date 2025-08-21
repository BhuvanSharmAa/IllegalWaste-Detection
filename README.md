# 🗑️ Illegal Waste Detection

This project focuses on detecting **illegal waste dumping** (such as construction waste and domestic garbage) using **deep learning and computer vision**.  
It leverages **EfficientNetB0** with transfer learning to classify whether an image contains waste or not.

---

## 📌 Project Overview
- Parses **Pascal VOC XML annotations** for dataset preparation  
- Performs **image preprocessing and augmentation** for robust training  
- Uses **EfficientNetB0 (pre-trained on ImageNet)** as the feature extractor  
- Binary classification output:  
  - `0` → No Waste  
  - `1` → Waste Detected  
- Implements **early stopping** to reduce overfitting  
- Saves the trained model as `.h5` for further use or deployment  

---
