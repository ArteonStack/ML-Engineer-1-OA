"""
Simplified face detection + recognition pipeline for a single video file.

Usage:
    python pipeline.py <video_path> [--db faces.db] [--threshold 0.45] [--det-size 640]

Steps:
    1. Decode every frame with PyAV
    2. Run InsightFace detection + embedding on each frame
    3. Store each detected face (embedding + metadata) in SQLite
    4. Deduplicate: cosine similarity loop over all stored embeddings
    5. Print unique face count
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import av
import numpy as np
from insightface.app import FaceAnalysis


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_face_app(det_size: int = 640) -> FaceAnalysis:
    app = FaceAnalysis(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(det_size, det_size))
    return app


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_idx  INTEGER NOT NULL,
            score      REAL,
            bbox_x1    REAL, bbox_y1 REAL, bbox_x2 REAL, bbox_y2 REAL,
            embedding  BLOB NOT NULL
        )
    """)
    conn.commit()
    return conn


def insert_face(
    conn: sqlite3.Connection,
    frame_idx: int,
    score: float,
    bbox: np.ndarray,
    embedding: np.ndarray,
) -> None:
    conn.execute(
        """INSERT INTO faces (frame_idx, score, bbox_x1, bbox_y1, bbox_x2, bbox_y2, embedding)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            frame_idx,
            float(score) if score is not None else None,
            float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]),
            embedding.astype(np.float32).tobytes(),
        ),
    )


def load_embeddings(conn: sqlite3.Connection) -> list[np.ndarray]:
    rows = conn.execute("SELECT embedding FROM faces").fetchall()
    return [np.frombuffer(row[0], dtype=np.float32) for row in rows]


# ---------------------------------------------------------------------------
# Video decoding
# ---------------------------------------------------------------------------

def iter_frames(video_path: str):
    """Yield (frame_idx, bgr_ndarray) for every video frame."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    stream.thread_count = 4
    for frame_idx, frame in enumerate(container.decode(stream)):
        yield frame_idx, frame.to_ndarray(format="bgr24")
    container.close()


# ---------------------------------------------------------------------------
# Detection + embedding
# ---------------------------------------------------------------------------

def process_video(
    video_path: str,
    app: FaceAnalysis,
    conn: sqlite3.Connection,
    min_face_size: int = 40,
) -> int:
    """Run detection on every frame, insert faces into DB. Returns total face count."""
    total = 0
    for frame_idx, frame in iter_frames(video_path):
        faces = app.get(frame)
        for face in faces:
            bbox = face.bbox
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if w < min_face_size or h < min_face_size:
                continue
            if face.embedding is None:
                continue
            insert_face(conn, frame_idx, face.det_score, bbox, face.embedding)
            total += 1
        if frame_idx % 100 == 0:
            print(f"  frame {frame_idx:>6}  faces so far: {total}")
            conn.commit()
    conn.commit()
    return total


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def deduplicate(embeddings: list[np.ndarray], threshold: float) -> list[np.ndarray]:
    """
    Simple O(n^2) dedup:
        for each embedding
            for each unique embedding already collected
                if cosine_sim > threshold  →  duplicate, skip
        else add to unique list
    """
    unique: list[np.ndarray] = []
    for emb in embeddings:
        is_duplicate = False
        for u in unique:
            if cosine_sim(emb, u) > threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append(emb)
    return unique


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Face pipeline OA")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--db", default="faces.db", help="SQLite output path")
    parser.add_argument("--threshold", type=float, default=0.45, help="Cosine sim dedup threshold")
    parser.add_argument("--det-size", type=int, default=640, help="InsightFace detection size")
    parser.add_argument("--min-face", type=int, default=40, help="Minimum face bbox size in px")
    args = parser.parse_args()

    if not Path(args.video).exists():
        sys.exit(f"Video not found: {args.video}")

    print("Loading model...")
    app = build_face_app(args.det_size)

    print(f"Opening DB: {args.db}")
    conn = init_db(args.db)

    print(f"Processing video: {args.video}")
    total_faces = process_video(args.video, app, conn, min_face_size=args.min_face)
    print(f"\nDetected {total_faces} faces across all frames.")

    print("Loading embeddings for dedup...")
    embeddings = load_embeddings(conn)
    conn.close()

    print(f"Running dedup (threshold={args.threshold})...")
    unique = deduplicate(embeddings, args.threshold)

    print(f"\nResult: {len(unique)} unique individuals out of {len(embeddings)} detections.")


if __name__ == "__main__":
    main()
