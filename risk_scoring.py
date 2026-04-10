"""
risk_scoring.py — RIANS Risk Formula: Risk = W × D × M × Z
All four factors are mandatory. Never simplify or drop Z.
"""

RISK_COLORS = {
    "HIGH":   (0, 0, 255),
    "MEDIUM": (0, 165, 255),
    "LOW":    (0, 255, 0),
}

# W — Object danger weights (0.0–1.0)
OBJECT_WEIGHTS = {
    # Custom trained classes
    "pothole":         0.90,
    "stair":           0.80,
    "stair_up":        0.75,
    "stair_down":      0.90,
    "speed_breaker":   0.65,
    "pole":            0.55,
    "ground_obstacle": 0.80,
    "zebra_crossing":  0.25,
    "door":            0.35,
    # COCO classes relevant to VI navigation
    "car":             0.95,
    "motorcycle":      0.92,
    "truck":           0.95,
    "bus":             0.90,
    "bicycle":         0.70,
    "person":          0.60,
    "dog":             0.50,
    "traffic light":   0.40,
    "stop sign":       0.35,
    "chair":           0.45,
}

# Z — Zone urgency multipliers
FRAME_ZONES = {
    "center": 1.5,
    "left":   0.8,
    "right":  0.8,
}

# Risk level thresholds (W×D×M×Z)
RISK_THRESHOLD   = 0.8
HIGH_THRESHOLD   = 2.5
MEDIUM_THRESHOLD = 0.8

# Objects that are physically fixed in place.
# The user moves toward them — they never move toward the user.
# Motion factor is always forced to 1.0 (stationary) for these classes.
STATIC_OBJECTS = {
    "stair",
    "stair_up",
    "stair_down",
    "speed_breaker",
    "pothole",
    "pole",
    "door",
    "zebra_crossing",
    "stop sign",
    "traffic light",
    "chair",
}


def get_object_weight(class_name: str) -> float:
    """Return danger weight W for a detected class. Default 0.5 for unknowns."""
    return OBJECT_WEIGHTS.get(class_name.lower(), 0.5)


def get_distance_factor(box_area: float, frame_area: float) -> tuple[str, float]:
    """
    Compute distance factor D and human-readable label.

    D = min(box_area / frame_area × 8, 4.0) — exponential, capped at 4.0.
    Label is a separate heuristic tier for audio messages.

    Args:
        box_area: Detected bounding box pixel area.
        frame_area: Full frame pixel area.

    Returns:
        (dist_label, D) — label string and float multiplier.
    """
    ratio = box_area / frame_area if frame_area > 0 else 0.0
    D = min(ratio * 8.0, 4.0)

    if ratio > 0.30:
        label = "very close"
    elif ratio > 0.15:
        label = "close"
    elif ratio > 0.05:
        label = "medium"
    else:
        label = "far"

    return label, D


# Keep alias for backward compatibility with main.py
def get_distance_zone(box_area: float, frame_area: float) -> tuple[str, float]:
    """Alias for get_distance_factor — returns (dist_label, D)."""
    return get_distance_factor(box_area, frame_area)


def get_direction(center_x: float, frame_width: int) -> str:
    """
    Map horizontal bounding box center to zone name.

    Uses the box CENTER x-coordinate (cx = (x1+x2)/2), not the left edge.
    frame_width must come from frame.shape[1], not frame.shape[0].

    Args:
        center_x:    Horizontal centre of the bounding box in pixels.
        frame_width: Frame width in pixels (frame.shape[1]).

    Returns:
        'left', 'center', or 'right'
    """
    third = frame_width / 3
    if center_x < third:
        return "left"
    elif center_x < 2 * third:
        return "center"
    else:
        return "right"


def get_zone_weight(direction: str) -> float:
    """Return zone urgency multiplier Z for a direction string."""
    return FRAME_ZONES.get(direction, 0.8)


def compute_risk(W: float, D: float, M: float, Z: float) -> tuple[str, float]:
    """
    Compute risk score and level using the full W×D×M×Z formula.

    Args:
        W: Object weight (0.0–1.0)
        D: Distance factor (0.0–4.0)
        M: Motion multiplier (0.7, 1.0, 1.4, or 1.8)
        Z: Zone urgency (0.8 or 1.5)

    Returns:
        (risk_level, risk_score) — level is 'HIGH', 'MEDIUM', or 'LOW'
    """
    score = W * D * M * Z

    if score >= HIGH_THRESHOLD:
        level = "HIGH"
    elif score >= MEDIUM_THRESHOLD:
        level = "MEDIUM"
    else:
        level = "LOW"

    return level, round(score, 3)
