# Multimodal Misleading Ads Classification
## Overview

This project builds a multimodal machine learning system to detect misleading advertisements by combining:

Text data (ad captions/descriptions)
Image data (ad visuals)

The model leverages:

PhoBERT for Vietnamese text understanding
Vision Transformer (ViT) for image feature extraction
A fusion neural network to combine both modalities
Key Idea

Instead of relying only on text, this system improves performance by learning from both:

“What the ad says” + “What the ad shows”

## 📂 Project Structure
├── Misleading_ads_classification.ipynb   # Main implementation
└── README.md
## 📊 Dataset
Multimodal dataset including:
text → advertisement content
image → associated image
label → misleading (1) / non-misleading (0)
## ⚠️ Challenges:
Class imbalance (handled using pos_weight)
Missing/corrupted images
Vietnamese language processing
Technologies Used
## 🔤 Text Model
vinai/phobert-base (PhoBERT)
Tokenized using HuggingFace AutoTokenizer
## 🖼️ Image Model
Vision Transformer (ViT)
Processed using ViTImageProcessor
## 🔗 Fusion Model

Custom MultimodalFusionModel:

Extracts features from:
Text encoder (PhoBERT)
Image encoder (ViT)
Concatenates embeddings
Passes through fully connected layers for classification
## 🔄 Workflow
1. Data Loading
Load dataset (text + image paths)
Handle missing or invalid images
2. Preprocessing
Text → tokenization (PhoBERT)
Image → resizing & normalization (ViT processor)
3. Train/Validation Split
Dataset split into training and validation sets
DataLoader used for batching
4. Model Architecture
Text (PhoBERT) ─┐
                ├──> Fusion Layer ───> Classifier ───> Output
Image (ViT)  ───┘
## 🏋️ Training
Loss Function: Binary Cross Entropy with Logits

Handles imbalance using:

pos_weight = negative_samples / positive_samples
Optimizer: Adam / AdamW
Device: GPU (if available)
Training Loop:
train_one_epoch()
evaluate()
Tracks:
Loss
Precision
Recall
F1-score
## 📈 Evaluation
Metrics:
Accuracy
Precision
Recall
F1-score (main metric)
Confusion Matrix
Visualization:
Confusion matrix plotted using:
matplotlib
seaborn
## 🔍 Prediction

The model can:

Take new ads (text + image)
Output probability of being misleading
## 🚀 How to Run
1. Install dependencies
pip install torch transformers pandas numpy matplotlib seaborn tqdm pillow
2. Run the notebook
jupyter notebook Misleading_ads_classification.ipynb
## 💡 Key Features

✅ Multimodal learning (text + image)
✅ Vietnamese NLP using PhoBERT
✅ Transformer-based architecture
✅ Handles class imbalance
✅ End-to-end pipeline (data → training → evaluation → prediction)

## ⚠️ Limitations
Requires GPU for efficient training
Performance depends on image quality
Dataset size may limit generalization
## 🔮 Future Improvements
Use BERT + CNN hybrid fine-tuning
Replace fusion with attention-based fusion
Use CLIP-style multimodal learning
Deploy as:
Web app (Flask / FastAPI)
Real-time ad moderation system
👨‍💻 Author
Ezra Pai
📜 License

This project is for academic and research purposes.
