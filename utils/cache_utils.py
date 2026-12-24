import hashlib
import json
import os
import pickle

from .video_utils import get_video_metadata

_CHUNK_BYTES = 65536


def _hash_file_head_tail(file_path):
    size = os.path.getsize(file_path)
    h = hashlib.sha256()
    h.update(str(size).encode("utf-8"))
    with open(file_path, "rb") as f:
        h.update(f.read(_CHUNK_BYTES))
        if size > _CHUNK_BYTES:
            f.seek(max(0, size - _CHUNK_BYTES))
            h.update(f.read(_CHUNK_BYTES))
    return h.hexdigest()


def compute_video_fingerprint(video_path):
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")
    meta = get_video_metadata(video_path)
    h = hashlib.sha256()
    h.update(_hash_file_head_tail(video_path).encode("utf-8"))
    h.update(f"|{meta['frame_count']}|{meta['fps']:.6f}|{meta['width']}x{meta['height']}".encode("utf-8"))
    return h.hexdigest(), meta


def compute_model_fingerprint(model_path):
    h = hashlib.sha256()
    if os.path.isfile(model_path):
        h.update(os.path.basename(model_path).encode("utf-8"))
        h.update(b"|")
        h.update(_hash_file_head_tail(model_path).encode("utf-8"))
    else:
        h.update(f"name:{model_path}".encode("utf-8"))
    return h.hexdigest()


def get_meta_path(stub_path):
    return f"{stub_path}.meta.json"


def get_fingerprinted_stub_path(base_stub_path, video_fp, model_fp):
    root, ext = os.path.splitext(base_stub_path)
    return f"{root}_{video_fp[:12]}_{model_fp[:8]}{ext}"


def write_cache_metadata(stub_path, video_fp, model_fp, frame_count, video_path, model_path):
    meta = {
        "video_fingerprint": video_fp,
        "model_fingerprint": model_fp,
        "frame_count": frame_count,
        "video_path": os.path.basename(video_path),
        "model_path": str(model_path),
    }
    meta_path = get_meta_path(stub_path)
    os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _load_matching_stub(candidate_path, video_fp, model_fp, expected_frames):
    meta_path = get_meta_path(candidate_path)
    if not (os.path.isfile(candidate_path) and os.path.isfile(meta_path)):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if (
        meta.get("video_fingerprint") != video_fp
        or meta.get("model_fingerprint") != model_fp
        or meta.get("frame_count") != expected_frames
    ):
        return None
    with open(candidate_path, "rb") as f:
        detections = pickle.load(f)
    if len(detections) != expected_frames:
        return None
    return detections


def resolve_or_load_cache(
    base_stub_path,
    video_fp,
    model_fp,
    expected_frames,
    video_path,
    model_path,
    allow_legacy_migration=False,
):
    """Return (detections_or_None, target_stub_path) for the given video and model."""
    fp_stub_path = get_fingerprinted_stub_path(base_stub_path, video_fp, model_fp)

    for candidate in (fp_stub_path, base_stub_path):
        detections = _load_matching_stub(candidate, video_fp, model_fp, expected_frames)
        if detections is not None:
            return detections, candidate

    # Legacy un-fingerprinted stub migration for the bundled default clip only
    if allow_legacy_migration and os.path.isfile(base_stub_path) and not os.path.isfile(get_meta_path(base_stub_path)):
        with open(base_stub_path, "rb") as f:
            detections = pickle.load(f)
        if len(detections) == expected_frames:
            write_cache_metadata(base_stub_path, video_fp, model_fp, expected_frames, video_path, model_path)
            return detections, base_stub_path

    return None, fp_stub_path
