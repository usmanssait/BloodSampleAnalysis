"""
Microscopic Blood Cell Counter & Anomaly Detector
Sample Slide & Video Generator

Student: Usman Sait | Roll No. 16 | Div B | Batch T5
College: K. J. Somaiya Institute of Technology
Subject: Image & Video Processing Mini Project
It creates:
- Normal circular Erythrocytes (RBCs) with biconcave central pallor
- Overlapping RBC clusters to test Marker-Controlled Watershed separation
- Visually irregular/elongated RBC candidates (high aspect ratio, low circularity)
- Stained Leukocytes (WBCs) with multi-lobed violet chromatin nuclei
- Small Thrombocytes (Platelets)
"""

import os
import cv2
import numpy as np

def generate_synthetic_blood_smear(width: int = 800, height: int = 600, seed: int = 42) -> np.ndarray:
    """
    Synthesizes a realistic 800x600 microscopic blood smear image.
    """
    np.random.seed(seed)

    # 1. Base slide background: pale creamy/yellowish microscope glass field with subtle gradient
    x_coords = np.linspace(-1, 1, width)
    y_coords = np.linspace(-1, 1, height)
    xv, yv = np.meshgrid(x_coords, y_coords)
    vignette = 1.0 - 0.15 * (xv**2 + yv**2)

    bg_base = np.zeros((height, width, 3), dtype=np.float32)
    bg_base[:, :, 0] = (228 + np.random.normal(0, 1.5, (height, width))) * vignette  # Blue
    bg_base[:, :, 1] = (235 + np.random.normal(0, 1.5, (height, width))) * vignette  # Green
    bg_base[:, :, 2] = (245 + np.random.normal(0, 1.5, (height, width))) * vignette  # Red
    img = np.clip(bg_base, 0, 255).astype(np.uint8)

    # Helper: draw normal RBC with central pallor
    def draw_normal_rbc(target_img, cx, cy, r_major, r_minor, angle):
        # Outer pinkish-red cell body
        outer_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(outer_mask, (cx, cy), (r_major, r_minor), angle, 0, 360, 255, -1)
        outer_mask = cv2.GaussianBlur(outer_mask, (5, 5), 1.0)
        
        # Inner central pallor (thinner biconcave center that transmits more light)
        inner_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(inner_mask, (cx, cy), (int(r_major * 0.45), int(r_minor * 0.45)), angle, 0, 360, 255, -1)
        inner_mask = cv2.GaussianBlur(inner_mask, (7, 7), 1.5)

        alpha_outer = (outer_mask / 255.0)[:, :, np.newaxis]
        alpha_inner = (inner_mask / 255.0)[:, :, np.newaxis]

        # RBC color: BGR (deep pinkish crimson: B=125, G=110, R=215)
        rbc_color = np.array([125, 110, 215], dtype=np.float32)
        # Pallor color: BGR (lighter pink: B=175, G=165, R=238)
        pallor_color = np.array([175, 165, 238], dtype=np.float32)

        cur_float = target_img.astype(np.float32)
        blended = cur_float * (1.0 - alpha_outer) + rbc_color * alpha_outer
        blended = blended * (1.0 - alpha_inner * 0.6) + pallor_color * (alpha_inner * 0.6)
        return np.clip(blended, 0, 255).astype(np.uint8)

    # Helper: draw abnormal / elongated RBC candidate
    def draw_abnormal_rbc(target_img, cx, cy, r_major, r_minor, angle, shape_type="elongated"):
        mask = np.zeros((height, width), dtype=np.uint8)
        if shape_type == "elongated":
            # Elongated / sickle-like candidate (aspect ratio > 2.2)
            cv2.ellipse(mask, (cx, cy), (r_major, r_minor), angle, 0, 360, 255, -1)
        elif shape_type == "crenated":
            # Irregular / notched polygon
            pts = []
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                r_var = r_major * (0.7 + 0.35 * np.sin(5 * a) + 0.15 * np.random.rand())
                px = int(cx + r_var * np.cos(a))
                py = int(cy + r_var * np.sin(a))
                pts.append([px, py])
            cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
        else:
            cv2.ellipse(mask, (cx, cy), (r_major, r_minor), angle, 0, 360, 255, -1)

        mask = cv2.GaussianBlur(mask, (5, 5), 1.0)
        alpha = (mask / 255.0)[:, :, np.newaxis]
        rbc_color = np.array([115, 95, 210], dtype=np.float32)

        cur_float = target_img.astype(np.float32)
        blended = cur_float * (1.0 - alpha) + rbc_color * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    # Helper: draw stained WBC (Leukocyte) with dark violet lobed nucleus & cytoplasm
    def draw_wbc(target_img, cx, cy, radius):
        # Cytoplasm (light bluish-violet)
        cyto_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(cyto_mask, (cx, cy), radius, 255, -1)
        cyto_mask = cv2.GaussianBlur(cyto_mask, (7, 7), 1.5)

        # Multi-lobed nucleus (deep intense violet Giemsa stain)
        nuc_mask = np.zeros((height, width), dtype=np.uint8)
        # 3 lobes
        cv2.circle(nuc_mask, (cx - int(radius * 0.35), cy - int(radius * 0.2)), int(radius * 0.42), 255, -1)
        cv2.circle(nuc_mask, (cx + int(radius * 0.3), cy - int(radius * 0.25)), int(radius * 0.38), 255, -1)
        cv2.circle(nuc_mask, (cx, cy + int(radius * 0.3)), int(radius * 0.45), 255, -1)
        nuc_mask = cv2.GaussianBlur(nuc_mask, (5, 5), 1.0)

        alpha_cyto = (cyto_mask / 255.0)[:, :, np.newaxis]
        alpha_nuc = (nuc_mask / 255.0)[:, :, np.newaxis]

        # Cytoplasm color: B=195, G=160, R=180
        cyto_color = np.array([195, 160, 180], dtype=np.float32)
        # Nucleus color: B=140, G=30, R=90 (Deep stained violet chromatin)
        nuc_color = np.array([140, 30, 90], dtype=np.float32)

        cur_float = target_img.astype(np.float32)
        blended = cur_float * (1.0 - alpha_cyto) + cyto_color * alpha_cyto
        blended = blended * (1.0 - alpha_nuc) + nuc_color * alpha_nuc
        return np.clip(blended, 0, 255).astype(np.uint8)

    # Helper: draw tiny platelet
    def draw_platelet(target_img, cx, cy):
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.circle(mask, (cx, cy), np.random.randint(5, 8), 255, -1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.8)
        alpha = (mask / 255.0)[:, :, np.newaxis]
        # Platelet color: B=135, G=60, R=115
        plt_color = np.array([135, 60, 115], dtype=np.float32)
        cur_float = target_img.astype(np.float32)
        blended = cur_float * (1.0 - alpha) + plt_color * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

    # 2. Place 30-35 Normal RBCs across the field (with a few touching pairs)
    normal_positions = [
        (85, 90, 22, 20, 15), (145, 85, 23, 21, -20), (220, 110, 21, 20, 5),
        (310, 85, 24, 22, 40), (420, 95, 22, 21, -10), (520, 120, 23, 22, 30),
        (630, 95, 21, 20, 0), (710, 115, 22, 21, -15),
        # Row 2 (with touching pair at 180 and 215)
        (90, 220, 23, 21, 10), (180, 210, 22, 21, 0), (215, 212, 22, 21, 15), # Touching pair!
        (340, 225, 23, 22, -30), (450, 230, 21, 20, 25), (580, 220, 22, 21, -5),
        (690, 230, 23, 22, 10),
        # Row 3 (touching cluster at 420 and 450)
        (80, 350, 22, 21, -10), (170, 340, 21, 20, 20), (280, 360, 23, 22, -15),
        (420, 345, 22, 21, 10), (450, 350, 22, 21, -20), # Touching pair!
        (560, 355, 23, 21, 5), (660, 360, 22, 21, 15), (730, 345, 21, 20, -10),
        # Row 4
        (100, 480, 22, 21, 30), (210, 470, 23, 22, -25), (320, 490, 21, 20, 10),
        (460, 480, 22, 21, 0), (570, 485, 23, 22, -10), (670, 475, 22, 21, 25)
    ]

    for (cx, cy, r1, r2, ang) in normal_positions:
        img = draw_normal_rbc(img, cx, cy, r1, r2, ang)

    # 3. Place 4-5 Abnormal RBC candidates (elongated / high aspect ratio / crenated)
    abnormal_positions = [
        (260, 170, 32, 12, 45, "elongated"),   # Aspect ratio = 32/12 = 2.67 > 2.20
        (500, 160, 34, 13, -35, "elongated"),  # Aspect ratio = 34/13 = 2.61 > 2.20
        (370, 420, 25, 24, 0, "crenated"),     # Low circularity / notched contour
        (720, 460, 33, 12, 70, "elongated")    # Elongated candidate
    ]
    for (cx, cy, r1, r2, ang, st) in abnormal_positions:
        img = draw_abnormal_rbc(img, cx, cy, r1, r2, ang, st)

    # 4. Place 2 stained Leukocytes (WBCs)
    wbc_positions = [
        (340, 140, 32),
        (620, 410, 34)
    ]
    for (cx, cy, rad) in wbc_positions:
        img = draw_wbc(img, cx, cy, rad)

    # 5. Place 4-6 small Platelets
    platelet_positions = [
        (140, 160), (470, 110), (260, 280), (620, 170), (150, 430), (510, 420)
    ]
    for (cx, cy) in platelet_positions:
        img = draw_platelet(img, cx, cy)

    # Subtle optical microscope blur and sensor noise
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    noise = np.random.normal(0, 2.0, (height, width, 3)).astype(np.float32)
    img_noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img_noisy


def generate_sample_video(output_path: str = "data/sample_video.mp4", num_frames: int = 60, fps: int = 15):
    """
    Generates a microscopic blood smear video simulating smooth microscope stage panning.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # Generate large background canvas
    canvas = generate_synthetic_blood_smear(width=1000, height=800, seed=101)
    frame_w, frame_h = 640, 480

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    for i in range(num_frames):
        # Simulate gentle microscope stage translation
        offset_x = int(50 + 150 * (i / num_frames))
        offset_y = int(60 + 80 * np.sin(i / 10.0))
        frame = canvas[offset_y:offset_y + frame_h, offset_x:offset_x + frame_w]
        out.write(frame)

    out.release()
    return output_path


if __name__ == "__main__":
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    sample_img_path = os.path.join(data_dir, "sample.jpg")

    smear = generate_synthetic_blood_smear(800, 600, seed=42)
    cv2.imwrite(sample_img_path, smear, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(os.path.join(data_dir, "sample.png"), smear)
    cv2.imwrite(os.path.join(data_dir, "sample.bmp"), smear)
    print(f"Sample blood smear image generated successfully: {sample_img_path}")

    # Generate sample video
    try:
        vid_path = os.path.join(data_dir, "sample_video.mp4")
        generate_sample_video(vid_path, num_frames=45, fps=15)
        print(f"Sample microscope video generated successfully: {vid_path}")
    except Exception as e:
        print(f"Video generation skipped: {e}")
