## Brain Tumor Detection and Segmentation from MRI using Deep Learning

An intelligent brain tumor detection and segmentation system that uses deep learning techniques to analyze brain MRI images. The system provides image preprocessing, tumor detection, segmentation visualization, tumor region analysis, and report generation. It offers a web-based interface built using Streamlit to help users explore MRI scans and understand the detected regions through visual outputs and analysis results.

## About

Brain Tumor Detection and Segmentation from MRI using Deep Learning is a Python-based project developed to demonstrate an AI-assisted approach for analyzing brain MRI scans.

Brain tumors can vary in size, shape, and location, making medical image analysis an important task in healthcare applications. Manually examining MRI images can be time-consuming, particularly when analyzing multiple scans.

This project addresses this challenge by providing an interactive system that processes uploaded MRI images and performs tumor detection and segmentation using deep learning model components.

The application supports MRI image uploads in formats such as PNG, JPG, and NIfTI. Uploaded images are validated, preprocessed, normalized, and converted into a suitable format for model analysis.

The system is designed around two deep learning components:


1. CNN-based detection: Identifies whether an MRI image may contain a tumor and produces a detection probability.
2. U-Net-based segmentation: Generates a segmentation mask to identify potential tumor regions.

The application also provides tumor-region visualization, contour detection, centroid calculation, area measurement, severity estimation, and downloadable reports.


## Features

1. AI-Based Tumor Detection: Uses a CNN-based model interface to estimate the probability of tumor presence in brain MRI images.
2. Tumor Segmentation: Uses a U-Net model interface to generate segmentation masks highlighting potential tumor regions.
3. MRI Image Upload: Supports uploading MRI images in PNG, JPG, NIfTI (.nii), and compressed NIfTI (.nii.gz) formats.
4. Image Preprocessing: Validates uploaded files, extracts MRI slices, resizes images, and normalizes them to 128 × 128 pixels.
5. Tumor Region Visualization: Displays segmentation masks, outer contours, and centroid overlays to highlight detected regions.
6. Tumor Area Analysis: Calculates the estimated tumor-region area in square millimeters and as a percentage of the brain image.
7. Severity Estimation: Provides Low, Medium, and High severity categories based on the implemented analysis logic.
8. Interactive Dashboard: Provides a Streamlit interface with Analyze, Pipeline, and About sections.
9. Demo Mode: Uses procedurally generated synthetic MRI images and simulated detection and segmentation results.
10. Real Model Support: Supports loading trained CNN and U-Net Keras models when the required model files and TensorFlow environment are available.
11. Report Generation: Generates downloadable text reports containing analysis results.
12. Image Export: Allows users to download the MRI segmentation overlay as a PNG image.
13. Error Handling: Validates file types and handles unsupported formats and missing model dependencies.
14. Sample MRI Images: Includes three synthetic MRI samples representing small, medium, and large tumor examples.

## Requirements
1. Operating System: Windows 10/11, Ubuntu, or another compatible operating system.
2. Programming Language: Python 3.9 or later.
3. Web Framework: Streamlit 1.36.0 or later.
4. Deep Learning Framework: TensorFlow 2.15.0 or later (optional, required for Real Model Mode).
5. Image Processing: OpenCV (opencv-python-headless).
6. Numerical Computing: NumPy.
7. Medical Image Processing: NiBabel for loading NIfTI medical imaging files.
8. Image Handling: Pillow (PIL).
9. Visualization: Matplotlib.
10. Development Environment: Visual Studio Code (VS Code) or another Python IDE.
11. Version Control: Git and GitHub.
12. Additional Dependencies: Python packages listed in requirements.txt.

## System Architecture

The system follows a modular MRI image analysis architecture. Uploaded MRI images are first validated and passed through the preprocessing module. The processed image is then analyzed by the CNN-based detection and U-Net-based segmentation components.

The analysis module processes the model outputs to identify potential tumor regions, calculate their location and size, estimate severity according to predefined rules, and generate visual overlays.

Finally, the Streamlit dashboard displays the analysis results and provides options to download segmentation images and text reports.

## System workflow


<img width="437" height="279" alt="Screenshot 2026-12-22 153914" src="https://github.com/user-attachments/assets/42a44f8e-846a-4c07-8e02-f6993cc9c3f8" />

## Project Structure

```
prototype/
│
├── .streamlit/
│
├── samples/
│   ├── sample_small_tumor.png
│   ├── sample_medium_tumor.png
│   └── sample_large_tumor.png
│
├── app.py
├── analysis.py
├── demo_data.py
├── model.py
├── preprocess.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Output

The application provides an interactive interface for uploading MRI images, analyzing potential tumor regions, visualizing segmentation results, and downloading reports.


<img width="854" height="479" alt="Screenshot 2026-12-22 151922" src="https://github.com/user-attachments/assets/93e1caba-365d-4775-b01b-5dee99681bd4" />


<img width="819" height="452" alt="Screenshot 2026-12-22 151951" src="https://github.com/user-attachments/assets/88718b27-ca96-48ec-af21-1a7c38769e9d" />


<img width="782" height="467" alt="Screenshot 2026-12-22 152012" src="https://github.com/user-attachments/assets/8637d455-4a78-4c8d-aa81-c68776fb3f36" />

## Result and Impact

The project demonstrates an AI-assisted approach to brain MRI image analysis using deep learning model integration and image processing techniques.

The system provides a structured workflow for analyzing MRI scans, identifying potential tumor regions, and visualizing segmentation results. It calculates important image-based measurements such as tumor-region area, centroid position, affected brain percentage, and number of separate regions.

The application also demonstrates the integration of CNN-based detection and U-Net-based segmentation within an interactive web interface.

#### The main outcomes include:

1. Simplified MRI image uploading and preprocessing.
2. Automated demonstration of tumor detection and segmentation workflows.
3. Visual identification of potential tumor regions using contour overlays.
4. Quantitative analysis of tumor-region measurements.
5. Severity categorization based on predefined image-analysis rules.
6. Downloadable analysis reports and segmentation images.
7. Support for both synthetic demonstration data and integration of trained deep learning models.

Overall Impact: The project demonstrates how deep learning and medical image processing can support MRI analysis through an interactive decision-support prototype. However, its outputs are not clinically validated and should not be used as a substitute for professional medical diagnosis.

## Articles Published / References


1. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," Medical Image Computing and Computer-Assisted Intervention (MICCAI), pp. 234–241, 2015. DOI: 10.1007/978-3-319-24574-4_28.
2. K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," International Conference on Learning Representations (ICLR), 2015.
3. A. H. S. Soltaninejad et al., research on automated brain tumor detection and segmentation using MRI.
