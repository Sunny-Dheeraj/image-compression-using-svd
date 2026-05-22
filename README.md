# Image Compression using SVD (Flask)

A Flask-based web application that compresses images using Singular Value Decomposition (SVD) and allows comparison of compression quality and size.

## Features
- Image upload (PNG/JPG)
- Image resizing for performance
- Manual multi-k compression
- Automatic k selection based on energy retention
- RGB channel-wise SVD compression
- PNG and JPEG output generation
- File size comparison
- PSNR quality metric

## Tech Stack
- Python
- Flask
- NumPy
- OpenCV
- HTML/CSS

## Project Structure
image-compression-svd/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── templates/
│   └── index.html
└── static/

## How to Run
pip install -r requirements.txt
python app.py

Open in browser:
http://127.0.0.1:5000/

## How It Works
The uploaded image is resized and split into RGB channels.
Singular Value Decomposition is applied independently to each channel.
Only the top-k singular values are retained to reconstruct the image.
Lower k values result in higher compression with reduced quality.

## Notes
- Generated images are stored temporarily in the static folder
- Output files are excluded from version control
- Intended for academic and experimental use

## Author
DHEERAJ KUMAR REDDY PAMURI
