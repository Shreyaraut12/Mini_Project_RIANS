import cv2

def draw_navigation_zones(frame, width, height):
    # Draw three vertical zones
    left_x = width // 3
    right_x = 2 * width // 3

    # Left zone line
    cv2.line(frame,
             (left_x, 0),
             (left_x, height),
             (200, 200, 200), 1)

    # Right zone line
    cv2.line(frame,
             (right_x, 0),
             (right_x, height),
             (200, 200, 200), 1)

    # Zone labels
    cv2.putText(frame, "LEFT",
                (left_x // 2 - 20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (200, 200, 200), 2)

    cv2.putText(frame, "CENTER",
                (left_x + (right_x - left_x) // 2 - 40, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (200, 200, 200), 2)

    cv2.putText(frame, "RIGHT",
                (right_x + (width - right_x) // 2 - 30, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (200, 200, 200), 2)