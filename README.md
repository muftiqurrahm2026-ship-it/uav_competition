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
