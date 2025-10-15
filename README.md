## 📌 Project Overview

This Docker container runs a multi-task deep learning model for ultrasound image analysis that can perform:

- **Segmentation** – Generates binary masks for ultrasound images  
- **Classification** – Classifies ultrasound images into predefined categories  
---

## Running inference

Pull the Docker image from Docker Hub:

```bash
docker pull leayivor/unetconvnext-tumormarker:v4
```

## Run the Docker Container

### For Segmentation Task

To run the **segmentation task** using the Docker container with GPU support:

```sh
docker run --gpus all --rm \
  -v [/path/to/input/images]:/input:ro \
  -v [/path/to/output]:/output \
  -it leayivor/unetconvnext-tumormarker:v4 python main.py -i /input -o /output -t seg -d gpu
```

### For Classification Task

To run the **classification task** using the Docker container with GPU support:

```sh
docker run --gpus all --rm \
  -v [/path/to/input/images]:/input:ro \
  -v [/path/to/output]:/output \
  -it leayivor/unetconvnext-tumormarker:v4 python main.py -i /input -o /output -t cls -d gpu
```

## Docker Parameters

- `--gpus all` — enable all available GPUs inside the container
- `--rm` — remove the container automatically after it stops
- `-v /host/path:/container/path` — mount a local directory into the container:
  - `/input:ro` — input image directory (read-only)
  - `/output` — output results directory
- `-it` — interactive mode
- `[image_name]` — the Docker image name

---

## Command-Line Arguments

- `-i, --input` — Path to input directory containing PNG ultrasound images
- `-o, --output` — Path to output directory
- `-t, --task` — Task to perform: `seg` for segmentation, `cls` for classification
- `-d, --device` — Device to use: `cpu` or `gpu` (default: `gpu`)

## Output Structure

### Segmentation Task Output

```
output_directory/
└── segmentation/
    ├── PACE_00001_000_BUS_mask.png
    ├── PACE_00002_001_BRE_mask.png
    └── ...
```

### Classification Task Output

```
output_directory/
└── classification/
    └── predictions.csv    # Contains image_id, label columns
```

#### predictions.csv

```
image_id,label
PACE_00001_000_BUS,Normal
PACE_00002_001_BRE,Benign
```
