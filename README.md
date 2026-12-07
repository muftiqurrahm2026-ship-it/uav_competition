## Overview

This project aims to develop a deep learning-based approach for detecting and counting vehicles and people in Unmanned Aerial Vehicle (UAV) imagery. Object detection is one of the most widely studied and successful applications of deep learning. However, detecting objects from an aerial perspective remains challenging because objects often appear significantly smaller than they do in conventional ground-level images. Although modern deep learning models achieve robust and almost near accurate results in detecting large and clearly visible objects, their accuracy decreases when dealing with small objects, particularly in arial images. Several factors contributes to make this task challenging for the models : high-altitude viewpoints, very small object scales, crowded scenes, etc.


To address this challenges, I choose a pretrained YOLOv8 model a widespread and famous object detection model capable of classifying and detecting a range of objects across different categories. I then fine-tuned the model on a small sample of UAV-perspective images to improve its ability to detect and recognize objects in aerial scenes. In this kaggle competition, we are challenged with two primary object categories: vehicles (cars, trucks, and buses) and people (pedestrians and people riding or sitting).


## Installation
To set up the environment do the following 

### 1. Clone the Repository

```bash
git clone https://github.com/muftiqurrahm2026-ship-it/uav_competition.git
cd uav_competition
git lfs pull
```

### 2. Create and Activate the Environment

```bash
conda create -n uav_yolo python=3.11 -y
conda activate uav_yolo
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```



## Dataset Preparation

### 1. Data Sampling

For this project, I randomly selected **100 UAV images** from the dataset provided in the CAP6415 Competition - Object Detection from UAV Perspective. Since each image contains a large number of objects, crowded scene, manually annotating all the images would be a arduous and cumbersome job. Therefore, due to the time constraints, I selected a smaller subset of 100 images to fine-tune the pretrained YOLOv8 model.


### 2. Bounding Box Annotation

After selecting the images, the next step was to prepare bounding-box annotations for the objects of interest. Each relevant object was labeled with its corresponding class and bounding-box coordinates.

For manual object annotation, I used [Roboflow Annotate](https://roboflow.com/annotate) to manually annotate 100 images for the yolov8 training. 

### 3. Preparing the Training Dataset
After obtaining the annotated images and their corresponding labels, I used `prepare_training_data.py` to organize the dataset for YOLOv8 training format.

1. Randomly selects 100 images using a fixed random seed (`42`).
2. Splits the selected images into **80% training (80 images)** and **20% validation (20 images)**.
3. Converts the annotation labels into the required YOLO format.
4. Creates separate datasets for vehicle detection and people detection.
5. Generates the `data.yaml` configuration files required for training.

To prepare the dataset, run:

```bash
python prepare_training_data.py --sample-size 100 
```

### 4. Dataset Directory Structure

The original images and annotation files are organized as follows:

```text
data/
├── images/
│   ├── 1.jpg
│   ├── 2.jpg
│   └── ...
│
└── labels/
    ├── 1.txt
    ├── 2.txt
    └── ...
```

After running the preparation script, the following directory structure is generated:

```text
prepared_data/
│
├── train_manifest.csv
├── val_manifest.csv
│
├── vehicles/
│   ├── data.yaml
│   ├── images/
│   │   ├── train/          # 80 training images
│   │   └── val/            # 20 validation images
│   └── labels/
│       ├── train/
│       └── val/
│
└── people/
    ├── data.yaml
    ├── images/
    │   ├── train/          # 80 training images
    │   └── val/            # 20 validation images
    └── labels/
        ├── train/
        └── val/
```
So in here, val data is produced from the 100 randomly sampled images. This allows me to monitor the model's performance during training, evaluate its generalization to unseen images  and it gives me preparation for the final validation dataset.