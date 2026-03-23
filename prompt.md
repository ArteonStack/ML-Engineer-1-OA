# Inference Optimization — Online Assessment

You are given `pipeline.py`, a working but deliberately unoptimized face detection and recognition pipeline.

It decodes every frame of a video, runs InsightFace detection + embedding on each frame, stores results in SQLite, then deduplicates faces using a cosine similarity loop.

Your task is to profile, optimize, and benchmark it.

---

## Setup

Test videos are provided in [this Google Drive folder](https://drive.google.com/drive/folders/1U3nghFirWCeu7WHbbolTfPD-CvUHMwjr?usp=drive_link).

You may use the free tier of Google Colab for all profiling and benchmarking — no local GPU is required.

```bash
pip install -r requirement.txt
python pipeline.py <your_video.mp4>
```

---

## Questions

### Part 1 — Read the code

**Q1.** Without running anything, identify **three distinct bottlenecks** in `pipeline.py` and explain why each one is slow. Be specific — reference function names and line numbers.

**Q2.** What is the time complexity of the `deduplicate` function as a function of `n` (number of stored face embeddings)? What does that mean for a 1-hour video at 30 fps with an average of 2 faces per frame?

---

### Part 2 — Benchmark

**Q3.** Add timing instrumentation to measure the wall-clock time spent in each of these three stages independently:

- Frame decoding (`iter_frames`)
- Model inference (`app.get`)
- Deduplication (`deduplicate`)

Run it on the provided video and report your numbers in a small table. Which stage dominates?

**Q4.** Use any profiling tool (`cProfile`, `py-spy`, `nvtop`, `nvidia-smi dmon`, or similar) to verify your answer to Q3. Paste the relevant output and explain what it tells you.

---

### Part 3 — Optimize

**Q5.** Optimize the model inference stage. For your implementation:

- Describe your approach and why you chose it
- Implement it in `pipeline.py`
- Show a before/after timing comparison

There is no single correct answer; we're interested in your reasoning and the results you achieve.

**Q6.** Choose **one** of the following stages to optimize next: frame decoding (`iter_frames`) or deduplication (`deduplicate`). For your implementation:

- Explain why you picked this stage over the other
- Describe your approach
- Implement it in `pipeline.py`
- Show a before/after timing comparison

**Q7 (stretch).** If you have time, implement one additional optimization targeting the remaining stage or any other bottleneck you identify. How much further does it move the needle?

---

### Part 4 — Design

**Q9.** The pipeline currently processes every frame. For a 30 fps surveillance video most consecutive frames are nearly identical. Describe a frame-skipping or keyframe-selection strategy that reduces redundant inference without significantly hurting detection recall. How would you measure the recall trade-off?

**Q10.** If this pipeline needed to run on a 24/7 live RTSP stream (instead of a file), what would break and what would you change? Address: memory, latency, dedup freshness, and crash recovery.

---

## Deliverables

- Modified `pipeline.py` with your optimizations applied
- A `results.md` with your answers to Parts 1–4, timing tables, and profiler output
- Any helper scripts used for benchmarking
