"""M6 – SRT Exporter.

Converts FusedSegment lists into SubRip (SRT) subtitle files:
- One combined SRT with speaker prefixes, e.g. ``[Jett]: Rush B!``.
- One SRT per agent containing only their lines.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models import FusedSegment, CVDetection

logger = logging.getLogger(__name__)


def _format_timestamp(seconds: float) -> str:
    """Convert seconds to SRT timestamp ``HH:MM:SS,mmm``."""
    s = max(0.0, seconds)
    hours = int(s // 3600)
    minutes = int((s % 3600) // 60)
    secs = int(s % 60)
    millis = int(round((s - int(s)) * 1000))
    millis = min(millis, 999)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _build_srt(segments: List[FusedSegment], include_speaker: bool = False) -> str:
    """Render *segments* as SRT text."""
    lines: List[str] = []
    for idx, seg in enumerate(segments, start=1):
        text = f"[{seg.speaker}]: {seg.text}" if include_speaker else seg.text
        lines.append(str(idx))
        lines.append(f"{_format_timestamp(seg.start)} --> {_format_timestamp(seg.end)}")
        lines.append(text.strip())
        lines.append("")
    return "\n".join(lines)


def export(
    segments: List[FusedSegment],
    output_dir: str | Path,
    task_id: str,
    audio_duration: float = 0.0,
    cv_detections: Optional[List[CVDetection]] = None,
    cv_total_frames: int = 0,
) -> Dict[str, str]:
    """Write SRT files and metadata.json, return a mapping of label → file path.

    Parameters
    ----------
    segments:
        Fused, speaker-resolved segments from M5.
    output_dir:
        Directory to write the SRT files into.
    task_id:
        Used for metadata.
    audio_duration:
        Duration of the source audio in seconds.
    cv_detections:
        Raw detections from M4 used for coverage metrics.
    cv_total_frames:
        Total number of frames processed in M4.

    Returns
    -------
    dict
        Keys are label; values are file paths.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    result: Dict[str, str] = {}

    # Combined SRT
    combined_path = out / "_combined.srt"
    combined_path.write_text(_build_srt(segments, include_speaker=True), encoding="utf-8")
    result["combined"] = str(combined_path)
    logger.info("M6 – wrote combined SRT: %s", combined_path)

    # Per-speaker SRTs
    by_speaker: Dict[str, List[FusedSegment]] = {}
    for seg in segments:
        by_speaker.setdefault(seg.speaker, []).append(seg)

    for speaker, spk_segs in sorted(by_speaker.items()):
        safe_name = speaker.replace(" ", "_").replace("/", "-")
        spk_path = out / f"{safe_name}.srt"
        spk_path.write_text(_build_srt(spk_segs, include_speaker=False), encoding="utf-8")
        result[speaker] = str(spk_path)
        logger.info("M6 – wrote speaker SRT: %s (%d segments)", spk_path, len(spk_segs))

    # Metadata.json
    # cv_coverage is the fraction of total processed M2 frames where M4 detected
    # at least one agent speaking.
    # unique_timestamps: count of frames with at least one CV detection.
    # cv_total_frames: total number of frames sampled by M2 from the video.
    # This metric provides the overall density of the CV-based signal.
    unique_timestamps = {d.timestamp for d in cv_detections} if cv_detections else set()
    detected_frames = len(unique_timestamps)
    cv_coverage = round(detected_frames / cv_total_frames, 4) if cv_total_frames > 0 else 0.0

    metadata: Dict[str, Any] = {
        "task_id": task_id,
        "segment_count": len(segments),
        "speakers": list(by_speaker.keys()),
        "audio_duration": round(audio_duration, 3),
        "cv_coverage": cv_coverage,
    }
    meta_path = out / "metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    result["metadata"] = str(meta_path)

    return result
