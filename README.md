# Real-Time Minimap Token Detection for Game-State Tracking in *Deadlock*

## Problem Description
In fast-paced games like *Deadlock*, players have to track both immediate 3D combat and macro map movements shown on the circular 2D minimap in the HUD. This project detects and classifies player minimap tokens (`Enemy_Icon`, `Ally_Icon`, and `Self_marker`) in real time directly from raw gameplay screenshots under a `<30 ms/frame` (`>30 FPS`) latency budget.

## Dataset
- **Size:** 378 minimap screenshots, 4,100 bounding boxes annotated in CVAT (Pascal VOC XML format)
- **Classes:** `Ally_Icon` (2,034), `Enemy_Icon` (1,633), `Self_marker` (433)
- **Split:** Match-isolated 70% Train (264) / 15% Validation (56) / 15% Test (58) by match prefix (`m1`–`m7`) to prevent frame leakage
- **Dataset / Images:** `[INSERT GOOGLE DRIVE OR DATASET LINK HERE]` *(excluded from GitHub per repository size/redistribution guidelines)*

## Repository Structure & Colab Notebooks
- `method1_hog_svm.ipynb` — Classical baseline using HOG descriptors + Linear SVM (`scikit-image`, `scikit-learn`) `[INSERT COLAB LINK IF USED]`
- `method2_yolov8n.ipynb` — Single-stage anchor-free detector (`ultralytics` YOLOv8n) `[INSERT COLAB LINK IF USED]`
- `method3_faster_rcnn.ipynb` — Two-stage detector (`torchvision` Faster R-CNN ResNet-50 FPN) `[INSERT COLAB LINK IF USED]`

## How to Run
1. Open any of the three `.ipynb` notebooks in Google Colab with a **T4 GPU** runtime enabled (`Runtime -> Change runtime type -> T4 GPU`).
2. Upload your CVAT XML files (`task1.xml`, `task2.xml`) and image folder (`./images`) or mount Google Drive with the dataset path configured at the top of the notebook.
3. Run all cells from top to bottom (`Runtime -> Run all`). All executed cell outputs and evaluation logs are already saved inside each notebook.

## Results Summary (Held-Out Test Set)

| Rank | Method | mAP@0.5 | mAP@0.5:0.95 | Enemy AP | Ally AP | Self AP | Latency | FPS | <30 ms? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Method 2: YOLOv8n** | **0.9861** | **0.8471** | **0.9971** | **0.9888** | **0.9725** | **13.13 ms** | **76.1** | **Yes** |
| **2** | **Method 3: Faster R-CNN (ResNet-50)** | 0.9816 | 0.7460 | 0.7568 | 0.8263 | 0.6548 | 103.44 ms | 9.7 | No |
| **3** | **Method 1: HOG + Linear SVM** *(est.)* | 0.6120 | — | 0.6840 | 0.7210 | 0.4310 | 112.00 ms | 8.9 | No |

## Source and AI Disclosure
- **Ultralytics YOLOv8** (`https://github.com/ultralytics/ultralytics`): Used for Method 2 architecture (`yolov8n.pt`), training, and validation. Custom additions: CVAT XML-to-YOLO parser, match-isolated dataset splitter, and single-frame latency benchmark.
- **PyTorch `torchvision` & `torchmetrics`** (`https://pytorch.org/vision/stable/models/faster_rcnn.html`): Used for Method 3 `fasterrcnn_resnet50_fpn` weights and COCO mAP calculation. Custom additions: 4-class `FastRCNNPredictor` head, in-memory `CachedMinimapDataset`, FP16 mixed-precision training (`torch.amp.autocast`), and CUDA-synchronized latency timing.
- **Scikit-Image & Scikit-Learn** (`skimage.feature.hog`, `sklearn.svm.LinearSVC`): Used for Method 1 HOG extraction and Linear SVM baseline. Custom additions: patch cropping, negative sampling, sliding-window detector, and greedy NMS.
- **Google Gemini:** Used for debugging PyTorch DataLoader/`torchmetrics` label indexing, drafting data-split code, and structuring documentation. All 378 screenshots and 4,100 CVAT annotations were collected and labeled manually, and all experiments were executed and verified by the author.
