# ML Engineer OA — ArteonStack

This repo contains the online assessment for a ML Engineer contract role at ArteonStack.

## Overview

The assessment involves profiling, optimizing, and benchmarking a face detection and recognition pipeline (`pipeline.py`). The pipeline processes a video file, detects faces using InsightFace, stores embeddings in SQLite, and deduplicates them via cosine similarity.

## Setup

```bash
pip install -r requirement.txt
python pipeline.py <your_video.mp4>
```
