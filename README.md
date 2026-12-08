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


### Training Pipeline

![Dual YOLO Training Pipeline](training_pipeline.png)

*Figure: Training pipeline showing two independent YOLOv8 models for vehicle and people detection and localization.*

### Loss Function

During training, both YOLOv8 models minimize a detection loss consisting of three components:

```math
\boxed{
\mathcal{L}_{total}
=
\lambda_{box}\mathcal{L}_{box}
+
\lambda_{cls}\mathcal{L}_{cls}
+
\lambda_{dfl}\mathcal{L}_{dfl}
}
```

Where:

- **Bounding Box Loss ($\mathcal{L}_{box}$):** Measures the difference between predicted and ground-truth bounding boxes using Complete Intersection over Union (CIoU). This helps the model accurately localize objects.
- **Classification Loss ($\mathcal{L}_{cls}$):** Uses Binary Cross-Entropy (BCE) to measure whether the model accurately predicts object classes.
- **Distribution Focal Loss ($\mathcal{L}_{dfl}$):** Improves bounding-box regression by learning more precise distributions of box coordinates.

For standard Ultralytics YOLOv8 detection training, the default loss weights are:


During each training iteration, the model parameters are updated to minimize this loss using backpropagation and gradient-based optimization.

### Run Model Training

To train both models, execute:

```bash
python train_yolo_model.py --model both --weights models/yolov8.pt --epochs 200 --batch 16 --imgsz 960 --device 0
```


## Kaggle Submission

After completing the training of the two pretrained YOLOv8 models, the final step is to generate predictions in the competition submission format.  
For this I took the sample_submission.csv file iterate over each image name and pass it to my pipeline. So for each image in the validation data I pass that image to the best_vehicle_model.pt and get the bounding box prediction and best_people_model.pt and get the people's bounding boxes. After that I simply count the number of bounding boxes and insert the result in the corresponding column of the corresponding row. 
The final output is a CSV file with the following format:


## Kaggle Submission

After completing the training of the two pretrained YOLOv8 models, the final step is to generate predictions in the required Kaggle competition submission format.

For this task, I took the `sample-solution.csv` file as a template and iterated through each image filename. Each  image was passed to my two trained models: the **best vehicle detection model** to predict bounding boxes for vehicles and the **best people detection model** to predict bounding boxes for people.

After obtaining the predictions, I counted the number of bounding boxes generated by each model. The resulting vehicle and people counts were then inserted into their respective columns in the corresponding row of the CSV file.

The final output is a `submission.csv` file with the following format:

```csv
Image,vehicles,people
image1.jpg,12,8
image2.jpg,5,3
```

### Inference Pipeline

![Inference Pipeline](inference_updated_2.png)

### Generate the Submission File

To generate the submission file, run:

```bash
python final_uav_submission.py --vehicle-weights "runs/vehicle_stage2_from_best/vehicles/weights/best.pt" --people-weights "runs/people_stage3_from_last/people/weights/best.pt" --images "data/validation" --device 0 --imgsz 960 --max-det 1000 --output submission.csv
```

### AI Assistance Acknowledgment

The overall pipeline idea, design, and methodology are entirely my own. I used AI tools solely for coding assistance, organizing the codebase, and preparing the GitHub repository.
