"""
Microscopic Blood Cell Counter & Anomaly Detector
Desktop GUI Application (PyQt5)

Student: Usman Sait | Roll No. 16 | Div B | Batch T5
College: K. J. Somaiya Institute of Technology
Subject: Image & Video Processing Mini Project

Run Desktop GUI:
    python main.py
"""

import sys
import os
import time
import cv2
import numpy as np
import pandas as pd

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QFileDialog, QTableWidget, QTableWidgetItem,
        QHeaderView, QTabWidget, QSplitter, QGroupBox, QSlider, QDialog,
        QScrollArea, QMessageBox, QComboBox, QSpinBox, QDoubleSpinBox,
        QStatusBar, QFrame, QGraphicsDropShadowEffect, QSizePolicy, QProgressBar
    )
    from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPainter, QPen, QLinearGradient, QPainterPath, QIcon
    from PyQt5.QtCore import Qt, QTimer, QRectF, QThread, pyqtSignal
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    # Stubs for headless environments
    class QDialog:
        def __init__(self, *args, **kwargs): pass
    class QMainWindow:
        def __init__(self, *args, **kwargs): pass

from processing import (
    load_and_validate_image,
    run_pipeline,
    export_results,
    generate_distribution_histograms
)
from classification import (
    get_classification_mode,
    CLASS_NORMAL_RBC,
    CLASS_ABNORMAL_RBC,
    CLASS_WBC,
    CLASS_PLATELET,
    CLASS_UNKNOWN
)

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

def asset_path(filename: str) -> str:
    return os.path.join(ASSET_DIR, filename)

if PYQT5_AVAILABLE:
    def draw_cover_pixmap(painter, pixmap, rect, align_left=False):
        if pixmap.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return
        scaled = pixmap.scaled(
            rect.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation
        )
        if align_left:
            x = rect.x()
        else:
            x = rect.x() + (rect.width() - scaled.width()) // 2
        y = rect.y() + (rect.height() - scaled.height()) // 2
        painter.save()
        painter.setClipRect(rect)
        painter.drawPixmap(x, y, scaled)
        painter.restore()

    class SidebarRail(QFrame):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.texture_pixmap = QPixmap(asset_path("Crimson Cell Sidebar Abstraction.png"))

        def paintEvent(self, event):
            painter = QPainter(self)
            rect = self.rect()

            # Deep dark burgundy / charcoal scientific base gradient
            base_grad = QLinearGradient(0, 0, 0, rect.height())
            base_grad.setColorAt(0.0, QColor("#181017"))
            base_grad.setColorAt(0.5, QColor("#120a11"))
            base_grad.setColorAt(1.0, QColor("#0d070c"))
            painter.fillRect(rect, base_grad)

            # Draw supplied blood-cell texture, preferring the left side of the artwork
            if not self.texture_pixmap.isNull():
                painter.save()
                painter.setOpacity(0.68)
                draw_cover_pixmap(painter, self.texture_pixmap, rect, align_left=True)
                painter.restore()

                # Elegant gradient tint to keep navigation typography and icons razor sharp
                overlay = QLinearGradient(0, 0, 0, rect.height())
                overlay.setColorAt(0.0, QColor(18, 12, 18, 140))
                overlay.setColorAt(0.4, QColor(14, 8, 14, 100))
                overlay.setColorAt(1.0, QColor(10, 6, 10, 160))
                painter.fillRect(rect, overlay)

            # Crisp separator line on right edge
            painter.setPen(QPen(QColor(55, 38, 50), 1))
            painter.drawLine(rect.width() - 1, 0, rect.width() - 1, rect.height())
            QFrame.paintEvent(self, event)

    ImageBackgroundFrame = SidebarRail

    class StartupImageWorker(QThread):
        image_processed = pyqtSignal(str, object, object)
        image_failed = pyqtSignal(str)
        progress_changed = pyqtSignal(object, str)

        def __init__(self, image_path, parent=None):
            super().__init__(parent)
            self.image_path = image_path

        def run(self):
            self.progress_changed.emit(5, "Opening selected image...")
            image, _, _, _, error = load_and_validate_image(self.image_path)
            if error:
                self.image_failed.emit(error)
                return
            try:
                self.progress_changed.emit(None, "Pre-processing and segmenting image...")
                result = run_pipeline(image)
            except Exception as error:
                self.image_failed.emit(str(error))
                return
            self.progress_changed.emit(94, "Extracting features and preparing results...")
            self.image_processed.emit(self.image_path, image, result)

    class ScientificBackgroundWidget(QWidget):
        """
        Clean, warm off-white / pale blush scientific background with faint microscopic texture.
        Strictly no text, no giant RBCs, no microscope, no decorative clutter behind content.
        """
        def __init__(self, parent=None):
            super().__init__(parent)

        def paintEvent(self, event):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            rect = self.rect()
            w, h = rect.width(), rect.height()

            # 1. Clean warm off-white / very pale blush subtle scientific gradient
            grad = QLinearGradient(0, 0, w, h)
            grad.setColorAt(0.0, QColor("#faf8f5"))
            grad.setColorAt(0.5, QColor("#f6f2ee"))
            grad.setColorAt(1.0, QColor("#f0eae4"))
            painter.fillRect(rect, grad)

            # 2. Extremely faint microscopic texture (faint grid + subtle cellular rings, ~3-4% opacity)
            painter.save()
            grid_pen = QPen(QColor(180, 160, 155, 12), 1)
            painter.setPen(grid_pen)
            step = 48
            for x in range(0, w, step):
                painter.drawLine(x, 0, x, h)
            for y in range(0, h, step):
                painter.drawLine(0, y, w, y)

            # Faint out-of-focus cell silhouettes at field depth
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(190, 140, 140, 9))
            faint_cells = (
                (0.06, 0.14, 22), (0.17, 0.36, 26), (0.12, 0.82, 20),
                (0.38, 0.09, 25), (0.46, 0.90, 22), (0.64, 0.07, 24),
                (0.76, 0.93, 28), (0.87, 0.20, 26), (0.94, 0.67, 24)
            )
            for fx, fy, r in faint_cells:
                cx = int(fx * w)
                cy = int(fy * h)
                painter.drawEllipse(cx - r, cy - r, r * 2, r * 2)

            painter.restore()

    PastelBackgroundWidget = ScientificBackgroundWidget

    class ScaledImageLabel(QLabel):
        def __init__(self, text="", parent=None):
            super().__init__(text, parent)
            self._source_pixmap = QPixmap()
            self.setAlignment(Qt.AlignCenter)
            self.setMinimumSize(0, 0)
            self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        def set_image(self, image):
            if image is None:
                self._source_pixmap = QPixmap()
                self.clear()
                return

            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

            image = np.ascontiguousarray(image)
            height, width, channels = image.shape
            qimage = QImage(
                image.data, width, height, image.strides[0], QImage.Format_RGB888
            ).copy()
            self.set_source_pixmap(QPixmap.fromImage(qimage))

        def set_source_pixmap(self, pixmap):
            self._source_pixmap = pixmap
            self.setText("")
            self._fit_source_image()

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self._fit_source_image()

        def _fit_source_image(self):
            if self._source_pixmap.isNull():
                return
            target_size = self.contentsRect().size()
            if target_size.width() <= 0 or target_size.height() <= 0:
                return
            QLabel.setPixmap(
                self,
                self._source_pixmap.scaled(
                    target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
else:
    class ScaledImageLabel:
        pass

if PYQT5_AVAILABLE:
    class StartupSplash(QWidget):
        def __init__(self):
            flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.SplashScreen
            super().__init__(None, flags)
            self.setWindowTitle("Microscopic Blood Cell Counter")
            self.setWindowIcon(QIcon(asset_path("Main app icon.png")))
            self.main_window = None
            self.worker = None
            self.background_pixmap = QPixmap(asset_path("SplashScreen.png"))
            screen = QApplication.primaryScreen()
            if screen is not None:
                available = screen.availableGeometry()
                aspect = self.background_pixmap.width() / max(1, self.background_pixmap.height())
                width = min(1180, int(available.width() * 0.94))
                height = min(780, int(available.height() * 0.92))
                if width / max(1, height) > aspect:
                    width = int(height * aspect)
                else:
                    height = int(width / aspect)
                self.resize(width, height)
                self.move(available.center() - self.rect().center())
            else:
                self.resize(1180, 787)

            self._build_ui()

        def _build_ui(self):
            outer_layout = QVBoxLayout(self)
            outer_layout.setContentsMargins(24, 20, 24, 22)

            # Top bar with close button
            top_bar = QHBoxLayout()
            top_bar.addStretch(1)
            close_btn = QPushButton("✕")
            close_btn.setFixedSize(28, 28)
            close_btn.setCursor(Qt.PointingHandCursor)
            close_btn.setToolTip("Close application (Esc)")
            close_btn.setStyleSheet("""
                QPushButton {
                    background: rgba(0, 0, 0, 0.4);
                    color: #ffffff;
                    border: 1px solid rgba(255, 255, 255, 0.25);
                    border-radius: 14px;
                    font-size: 10pt;
                    font-weight: 700;
                }
                QPushButton:hover {
                    background: #dc2626;
                    border-color: #ef4444;
                }
            """)
            close_btn.clicked.connect(self.close)
            top_bar.addWidget(close_btn)
            outer_layout.addLayout(top_bar)

            outer_layout.addStretch(1)

            action_panel = QFrame()
            action_panel.setObjectName("splashActionPanel")
            action_panel.setStyleSheet("""
                QFrame#splashActionPanel {
                    background: rgba(255, 253, 249, 0.94);
                    border: 1px solid rgba(255, 255, 255, 0.85);
                    border-radius: 10px;
                }
                QLabel#splashPrompt {
                    color: #1e293b;
                    font-size: 10.5pt;
                    font-weight: 700;
                    font-family: 'Segoe UI', sans-serif;
                }
                QLabel#splashStatus {
                    color: #64748b;
                    font-size: 8pt;
                    font-family: 'Segoe UI', sans-serif;
                }
                QPushButton#selectImageButton {
                    background: #8b1d28;
                    color: #ffffff;
                    border: 1px solid #751721;
                    border-radius: 6px;
                    padding: 9px 18px;
                    font-size: 8.5pt;
                    font-weight: 600;
                }
                QPushButton#selectImageButton:hover {
                    background: #a32230;
                }
                QPushButton#selectImageButton:disabled {
                    background: #94a3b8;
                    border-color: #94a3b8;
                }
                QPushButton#sampleButton {
                    background: #ffffff;
                    color: #334155;
                    border: 1px solid #cbd5e1;
                    border-radius: 6px;
                    padding: 9px 16px;
                    font-size: 8.5pt;
                    font-weight: 600;
                }
                QPushButton#sampleButton:hover {
                    background: #f8fafc;
                    border-color: #94a3b8;
                }
                QPushButton#sampleButton:disabled {
                    color: #94a3b8;
                    border-color: #e2e8f0;
                }
                QProgressBar {
                    background: #eee6df;
                    border: 0;
                    border-radius: 3px;
                    height: 6px;
                    color: transparent;
                }
                QProgressBar::chunk {
                    background: #8b1d28;
                    border-radius: 3px;
                }
            """)
            panel_layout = QVBoxLayout(action_panel)
            panel_layout.setContentsMargins(18, 14, 18, 14)
            panel_layout.setSpacing(10)

            action_row = QHBoxLayout()
            action_copy = QVBoxLayout()
            action_copy.setSpacing(3)
            prompt = QLabel("Select an image to begin")
            prompt.setObjectName("splashPrompt")
            action_copy.addWidget(prompt)
            self.status_label = QLabel("Local processing · No internet required")
            self.status_label.setObjectName("splashStatus")
            action_copy.addWidget(self.status_label)
            action_row.addLayout(action_copy, 1)

            self.sample_button = QPushButton("Load sample smear")
            self.sample_button.setObjectName("sampleButton")
            self.sample_button.setToolTip("Quick start with included Giemsa blood smear")
            self.sample_button.clicked.connect(self._load_sample)
            action_row.addWidget(self.sample_button)

            self.select_image_button = QPushButton("Open image")
            self.select_image_button.setObjectName("selectImageButton")
            self.select_image_button.setToolTip("Choose a microscope blood smear file")
            self.select_image_button.clicked.connect(self._select_image)
            action_row.addWidget(self.select_image_button)
            panel_layout.addLayout(action_row)

            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setTextVisible(False)
            self.progress_bar.hide()
            panel_layout.addWidget(self.progress_bar)

            outer_layout.addWidget(action_panel)

        def _set_loading(self, status, progress):
            self.status_label.setText(status)
            self.progress_bar.show()
            if progress is not None:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(progress)
            else:
                self.progress_bar.setRange(0, 0)

        def _on_image_ready(self, filepath, image, result):
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.status_label.setText("Opening analysis workspace...")
            self.main_window = BloodCellCounterApp()
            self.main_window.load_image_file(filepath, preloaded_image=image, pipeline_result=result)
            self.main_window.show()
            self.main_window.raise_()
            self.main_window.activateWindow()
            self.close()

        def _on_image_failed(self, message):
            self.select_image_button.setEnabled(True)
            self.sample_button.setEnabled(True)
            self.select_image_button.setText("Open image")
            self.progress_bar.hide()
            self.status_label.setText(f"Error: {message}")

        def _on_progress(self, progress, status):
            self._set_loading(status, progress)

        def paintEvent(self, event):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing)
            draw_cover_pixmap(painter, self.background_pixmap, self.rect())
            rect = self.rect()
            vignette = QLinearGradient(0, rect.height() * 0.72, 0, rect.height())
            vignette.setColorAt(0.0, QColor(0, 0, 0, 0))
            vignette.setColorAt(1.0, QColor(0, 0, 0, 75))
            painter.fillRect(rect, vignette)
            painter.setPen(QPen(QColor(255, 255, 255, 45), 1))
            painter.drawRect(0, 0, rect.width() - 1, rect.height() - 1)

        def keyPressEvent(self, event):
            if event.key() == Qt.Key_Escape:
                self.close()
            else:
                super().keyPressEvent(event)

        def _load_sample(self):
            sample_candidates = [
                os.path.join(os.path.dirname(__file__), "samples", "sample1_giemsa_blood_smear.jpg"),
                os.path.join(os.path.dirname(__file__), "data", "sample.bmp"),
            ]
            sample_path = next((p for p in sample_candidates if os.path.exists(p)), None)
            if not sample_path:
                QMessageBox.warning(self, "No Sample Found", "Could not locate default sample image in workspace.")
                return
            self._start_processing(sample_path)

        def _select_image(self):
            if self.worker is not None and self.worker.isRunning():
                return
            filepath, _ = QFileDialog.getOpenFileName(
                self,
                "Select a blood-smear image",
                "",
                "Microscopy Images (*.jpg *.jpeg *.png *.bmp *.tif);;All Files (*)"
            )
            if not filepath:
                return
            self._start_processing(filepath)

        def _start_processing(self, filepath):
            self.select_image_button.setEnabled(False)
            self.sample_button.setEnabled(False)
            self._set_loading("Opening selected image...", 0)
            self.worker = StartupImageWorker(filepath, self)
            self.worker.progress_changed.connect(self._on_progress)
            self.worker.image_processed.connect(self._on_image_ready)
            self.worker.image_failed.connect(self._on_image_failed)
            self.worker.start()

STAGE_PRESENTATION = (
    ("1_original", "Stage 1 - Image Acquisition"),
    ("2_enhanced", "Stage 2 - Pre-processing"),
    ("3_binary", "Stage 3 - Segmentation"),
    ("4_morph", "Stage 4 - Morphological Cleaning"),
    ("5_distance", "Stage 5 - Distance Transform"),
    ("6_watershed", "Stage 6 - Marker-Controlled Watershed"),
    ("7_overlay", "Stage 7 - Classification & Results")
)


class PipelineSlideshowDialog(QDialog):
    """
    Polished Fullscreen Slideshow & 7-Stage Digital Image Processing Inspector.
    Provides a separate, high-resolution presentation window with:
    - 7 Sequential transformation stages (Acquisition to Classification)
    - Fullscreen toggle (F11 / button)
    - Single-pass non-repeating autoplay slideshow with play/pause
    - Interactive previous/next and direct stage selection
    - Detailed morphological, CV algorithm, and biological descriptions
    """
    def __init__(self, stages_dict: dict, parent=None, selected_stage=None, auto_play=False):
        super().__init__(parent)
        self.setWindowTitle("Computer Vision Pipeline - 7-Stage Visual Inspector & Slideshow")
        self.setWindowIcon(QIcon(asset_path("Main app icon.png")))
        self.resize(1180, 800)
        self.stages_dict = stages_dict
        self.current_index = 0
        self.is_playing = False
        self.timer = QTimer(self)
        self.timer.setInterval(2200)
        self.timer.timeout.connect(self._advance_slideshow)

        self.stage_specs = [
            (
                "1_original",
                "Stage 1: Raw Image Acquisition (RGB)",
                "Microscope brightfield slide acquisition",
                "cv2.imread / Live Camera Feed",
                "Preserves full color channels (RGB) under 40x/100x magnification without lossy compression.",
                "Original brightfield microscopy field. Displays unenhanced red blood cells, purple-stained leukocytes, and background plasma."
            ),
            (
                "2_enhanced",
                "Stage 2: CLAHE Contrast Enhancement",
                "Adaptive local histogram equalization",
                "cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))",
                "Locally amplifies contrast gradients at cytoplasmic and nuclear boundaries while avoiding global over-saturation.",
                "Sharpens cellular membranes against pale blood serum, revealing fine internal texture and preparing for bimodal thresholding."
            ),
            (
                "3_binary",
                "Stage 3: Otsu Bimodal Segmentation Mask",
                "Automatic variance-minimizing thresholding",
                "cv2.threshold(..., cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)",
                "Calculates an optimal global threshold that separates cell foreground clusters from background illumination gradients.",
                "Generates an inverted binary mask where all prospective cellular bodies are marked as white foreground (255) against black plasma (0)."
            ),
            (
                "4_morph",
                "Stage 4: Morphological Cleaning & Pallor Bridging",
                "Mathematical morphology opening and closing",
                "cv2.morphologyEx(MORPH_OPEN) → cv2.morphologyEx(MORPH_CLOSE)",
                "3x3 elliptical structuring element. Opening removes isolated stain fragments; closing seals biconcave central pallors.",
                "Cleans optical noise, eliminates stray platelet dust, and bridges the central indentation of red blood cells into solid contours."
            ),
            (
                "5_distance",
                "Stage 5: Euclidean Distance Transform Relief",
                "Distance metric calculation from foreground to border",
                "cv2.distanceTransform(..., cv2.DIST_L2, 5)",
                "Calculates Euclidean distance of each pixel to nearest background point. Normalized to [0, 255] relief for visual inspection.",
                "Constructs steep topological summits at cell centers, effectively decoupling interconnected and overlapping erythrocyte clusters."
            ),
            (
                "6_watershed",
                "Stage 6: Marker-Controlled Watershed Basins",
                "Topographic immersion simulation",
                "cv2.watershed(rgb, markers) with peak markers",
                "Uses regional distance maxima as drainage seeds. Basins fill until boundary ridges separate adjacent touching boundaries.",
                "Accurately separates clumped and touching blood cells along true physical lines of contact without artificial truncation."
            ),
            (
                "7_overlay",
                "Stage 7: Morphological Classification & Overlays",
                "Rule-based feature extraction and cellular auditing",
                "Contour properties (Area, Circularity, Aspect Ratio, Solidity, HSV)",
                "Extracts metric descriptors per isolated cell to classify Normal RBC (Green), Abnormal RBC (Red), WBC (Blue), Platelet (Orange).",
                "Final clinical output overlay. Bounding boxes highlight categorized cells and flag sickle, crenated, and tear-drop anomalies."
            )
        ]

        if selected_stage is not None:
            for idx, spec in enumerate(self.stage_specs):
                if spec[0] == selected_stage:
                    self.current_index = idx
                    break

        self._build_ui()
        self._update_stage_view()

        if auto_play:
            self._toggle_slideshow()

    def _build_ui(self):
        self.setStyleSheet("""
            QDialog {
                background: #0b0f17;
                color: #f8fafc;
            }
            QLabel {
                color: #f8fafc;
            }
        """)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(18, 14, 18, 14)
        main_layout.setSpacing(12)

        # Top Bar: Brand, Stage Navigation Pills, Fullscreen & Close
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        brand_box = QHBoxLayout()
        brand_box.setSpacing(8)
        logo = QLabel()
        logo.setFixedSize(26, 26)
        logo_pix = QPixmap(asset_path("Main app icon.png"))
        if not logo_pix.isNull():
            logo.setPixmap(logo_pix.scaled(26, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        brand_box.addWidget(logo)
        title_lbl = QLabel("7-STAGE CV PIPELINE SLIDESHOW")
        title_lbl.setStyleSheet("font-size: 8.5pt; font-weight: 700; color: #e2e8f0; letter-spacing: 0.5px;")
        brand_box.addWidget(title_lbl)
        top_bar.addLayout(brand_box)
        top_bar.addSpacing(14)

        # Stage Navigation Pills
        self.pill_buttons = []
        pill_layout = QHBoxLayout()
        pill_layout.setSpacing(4)
        short_names = ["01 Raw", "02 CLAHE", "03 Otsu", "04 Morph", "05 Distance", "06 Watershed", "07 Results"]
        for idx, sname in enumerate(short_names):
            pbtn = QPushButton(sname)
            pbtn.setCursor(Qt.PointingHandCursor)
            pbtn.setStyleSheet("""
                QPushButton {
                    background: #1e293b; color: #94a3b8; border: 1px solid #334155;
                    border-radius: 4px; padding: 5px 9px; font-size: 8pt; font-weight: 600;
                }
                QPushButton:hover {
                    background: #334155; color: #ffffff;
                }
            """)
            pbtn.clicked.connect(lambda checked, i=idx: self._jump_to_stage(i))
            pill_layout.addWidget(pbtn)
            self.pill_buttons.append(pbtn)
        top_bar.addLayout(pill_layout)

        top_bar.addStretch(1)

        # Fullscreen Toggle Button
        self.btn_fullscreen = QPushButton("⛶ Fullscreen")
        self.btn_fullscreen.setCursor(Qt.PointingHandCursor)
        self.btn_fullscreen.setStyleSheet("""
            QPushButton {
                background: #1e293b; color: #f8fafc; border: 1px solid #475569;
                border-radius: 5px; padding: 6px 12px; font-size: 8.5pt; font-weight: 600;
            }
            QPushButton:hover {
                background: #334155;
            }
        """)
        self.btn_fullscreen.clicked.connect(self._toggle_fullscreen)
        top_bar.addWidget(self.btn_fullscreen)

        # Close Button
        btn_close = QPushButton("✕")
        btn_close.setFixedSize(30, 30)
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.setStyleSheet("""
            QPushButton {
                background: rgba(255, 255, 255, 0.08); color: #f8fafc; border: 0;
                border-radius: 15px; font-size: 10pt; font-weight: 700;
            }
            QPushButton:hover {
                background: #dc2626; color: #ffffff;
            }
        """)
        btn_close.clicked.connect(self.accept)
        top_bar.addWidget(btn_close)

        main_layout.addLayout(top_bar)

        # Center Body: Large Viewport on Left, Rich Explanations on Right
        center_splitter = QSplitter(Qt.Horizontal)
        center_splitter.setStyleSheet("QSplitter::handle { background: transparent; width: 8px; }")

        # Large Image Viewport Frame
        img_container = QFrame()
        img_container.setStyleSheet("background: #030712; border: 1px solid #1f2937; border-radius: 8px;")
        img_layout = QVBoxLayout(img_container)
        img_layout.setContentsMargins(10, 10, 10, 10)
        self.stage_img_lbl = ScaledImageLabel()
        self.stage_img_lbl.setAlignment(Qt.AlignCenter)
        self.stage_img_lbl.setStyleSheet("background: transparent; border: 0;")
        img_layout.addWidget(self.stage_img_lbl)
        center_splitter.addWidget(img_container)

        # Right Info Sidebar Card
        info_panel = QFrame()
        info_panel.setFixedWidth(340)
        info_panel.setStyleSheet("background: #111827; border: 1px solid #1f2937; border-radius: 8px;")
        info_layout = QVBoxLayout(info_panel)
        info_layout.setContentsMargins(16, 16, 16, 16)
        info_layout.setSpacing(10)

        self.lbl_stage_badge = QLabel("STAGE 01 / 07")
        self.lbl_stage_badge.setStyleSheet("color: #38bdf8; font-size: 8pt; font-weight: 700; letter-spacing: 0.5px;")
        info_layout.addWidget(self.lbl_stage_badge)

        self.lbl_stage_title = QLabel("Stage Title")
        self.lbl_stage_title.setStyleSheet("color: #ffffff; font-size: 13pt; font-weight: 700; font-family: 'Segoe UI';")
        self.lbl_stage_title.setWordWrap(True)
        info_layout.addWidget(self.lbl_stage_title)

        self.lbl_stage_subtitle = QLabel("Subtitle")
        self.lbl_stage_subtitle.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-style: italic;")
        self.lbl_stage_subtitle.setWordWrap(True)
        info_layout.addWidget(self.lbl_stage_subtitle)

        # Method Pill
        method_box = QFrame()
        method_box.setStyleSheet("background: #1e293b; border-left: 3px solid #8b1d28; border-radius: 4px; padding: 6px;")
        mb_layout = QVBoxLayout(method_box)
        mb_layout.setContentsMargins(8, 6, 8, 6)
        mb_layout.setSpacing(2)
        mb_lbl = QLabel("OPENCV / ALGORITHM METHOD")
        mb_lbl.setStyleSheet("color: #94a3b8; font-size: 7pt; font-weight: 700;")
        self.lbl_stage_method = QLabel("cv2.method")
        self.lbl_stage_method.setStyleSheet("color: #f8fafc; font-size: 8pt; font-family: 'Consolas', monospace; font-weight: 600;")
        self.lbl_stage_method.setWordWrap(True)
        mb_layout.addWidget(mb_lbl)
        mb_layout.addWidget(self.lbl_stage_method)
        info_layout.addWidget(method_box)

        # Digital Image Processing Details
        desc_box = QFrame()
        desc_box.setStyleSheet("background: #1e293b; border: 1px solid #334155; border-radius: 6px;")
        db_layout = QVBoxLayout(desc_box)
        db_layout.setContentsMargins(10, 8, 10, 8)
        db_layout.setSpacing(6)
        db_lbl = QLabel("DIGITAL IMAGE PROCESSING DETAILS")
        db_lbl.setStyleSheet("color: #38bdf8; font-size: 7.5pt; font-weight: 700;")
        self.lbl_stage_details = QLabel("Details...")
        self.lbl_stage_details.setStyleSheet("color: #cbd5e1; font-size: 8pt; line-height: 1.4;")
        self.lbl_stage_details.setWordWrap(True)
        db_layout.addWidget(db_lbl)
        db_layout.addWidget(self.lbl_stage_details)
        info_layout.addWidget(desc_box)

        bio_box = QFrame()
        bio_box.setStyleSheet("background: #1e293b; border: 1px solid #334155; border-radius: 6px;")
        bb_layout = QVBoxLayout(bio_box)
        bb_layout.setContentsMargins(10, 8, 10, 8)
        bb_layout.setSpacing(6)
        bb_lbl = QLabel("HEMATOLOGICAL & CLINICAL ROLE")
        bb_lbl.setStyleSheet("color: #4ade80; font-size: 7.5pt; font-weight: 700;")
        self.lbl_stage_bio = QLabel("Bio...")
        self.lbl_stage_bio.setStyleSheet("color: #cbd5e1; font-size: 8pt; line-height: 1.4;")
        self.lbl_stage_bio.setWordWrap(True)
        bb_layout.addWidget(bb_lbl)
        bb_layout.addWidget(self.lbl_stage_bio)
        info_layout.addWidget(bio_box)

        info_layout.addStretch(1)

        tip_lbl = QLabel("Keyboard: Space (Play/Pause) • ◀/▶ (Step) • F11 (Fullscreen) • Esc (Exit)")
        tip_lbl.setStyleSheet("color: #64748b; font-size: 7.5pt;")
        tip_lbl.setWordWrap(True)
        info_layout.addWidget(tip_lbl)

        center_splitter.addWidget(info_panel)
        center_splitter.setStretchFactor(0, 10)
        center_splitter.setStretchFactor(1, 4)
        main_layout.addWidget(center_splitter, stretch=1)

        # Bottom Slideshow Controls: Prev, Play/Pause, Next, Complete
        control_bar = QFrame()
        control_bar.setStyleSheet("background: #111827; border: 1px solid #1f2937; border-radius: 8px; padding: 4px;")
        cb_layout = QHBoxLayout(control_bar)
        cb_layout.setContentsMargins(12, 8, 12, 8)
        cb_layout.setSpacing(10)

        self.btn_prev = QPushButton("◀  Previous")
        self.btn_prev.setCursor(Qt.PointingHandCursor)
        self.btn_prev.setStyleSheet("""
            QPushButton {
                background: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 5px; padding: 8px 16px; font-size: 8.5pt; font-weight: 600;
            }
            QPushButton:hover { background: #334155; }
            QPushButton:disabled { color: #64748b; border-color: #1e293b; }
        """)
        self.btn_prev.clicked.connect(self._prev_stage)
        cb_layout.addWidget(self.btn_prev)

        self.btn_play = QPushButton("▶  Play Slideshow")
        self.btn_play.setCursor(Qt.PointingHandCursor)
        self.btn_play.setStyleSheet("""
            QPushButton {
                background: #8b1d28; color: #ffffff; border: 1px solid #751721;
                border-radius: 5px; padding: 8px 20px; font-size: 8.5pt; font-weight: 700;
            }
            QPushButton:hover { background: #a32230; }
        """)
        self.btn_play.clicked.connect(self._toggle_slideshow)
        cb_layout.addWidget(self.btn_play)

        self.btn_next = QPushButton("Next  ▶")
        self.btn_next.setCursor(Qt.PointingHandCursor)
        self.btn_next.setStyleSheet("""
            QPushButton {
                background: #1e293b; color: #f8fafc; border: 1px solid #334155;
                border-radius: 5px; padding: 8px 16px; font-size: 8.5pt; font-weight: 600;
            }
            QPushButton:hover { background: #334155; }
            QPushButton:disabled { color: #64748b; border-color: #1e293b; }
        """)
        self.btn_next.clicked.connect(self._next_stage)
        cb_layout.addWidget(self.btn_next)

        cb_layout.addSpacing(16)
        self.lbl_progress = QLabel("Stage 1 of 7")
        self.lbl_progress.setStyleSheet("color: #94a3b8; font-size: 8.5pt; font-weight: 600;")
        cb_layout.addWidget(self.lbl_progress)

        cb_layout.addStretch(1)

        btn_finish = QPushButton("✓  View Analysis Results")
        btn_finish.setCursor(Qt.PointingHandCursor)
        btn_finish.setStyleSheet("""
            QPushButton {
                background: #16a34a; color: #ffffff; border: 1px solid #15803d;
                border-radius: 5px; padding: 8px 18px; font-size: 8.5pt; font-weight: 700;
            }
            QPushButton:hover { background: #22c55e; }
        """)
        btn_finish.clicked.connect(self.accept)
        cb_layout.addWidget(btn_finish)

        main_layout.addWidget(control_bar)

    def _update_stage_view(self):
        spec = self.stage_specs[self.current_index]
        key, title, subtitle, method, details, bio = spec

        self.lbl_stage_badge.setText(f"STAGE 0{self.current_index + 1} / 07")
        self.lbl_stage_title.setText(title.split(": ")[-1])
        self.lbl_stage_subtitle.setText(subtitle)
        self.lbl_stage_method.setText(method)
        self.lbl_stage_details.setText(details)
        self.lbl_stage_bio.setText(bio)
        self.lbl_progress.setText(f"Stage {self.current_index + 1} of 7")

        img = self.stages_dict.get(key)
        if img is not None:
            self.stage_img_lbl.set_image(img)
        else:
            self.stage_img_lbl.clear()
            self.stage_img_lbl.setText("Stage image unavailable")

        for idx, pbtn in enumerate(self.pill_buttons):
            if idx == self.current_index:
                pbtn.setStyleSheet("""
                    QPushButton {
                        background: #8b1d28; color: #ffffff; border: 1px solid #a32230;
                        border-radius: 4px; padding: 5px 9px; font-size: 8pt; font-weight: 700;
                    }
                """)
            elif idx < self.current_index:
                pbtn.setStyleSheet("""
                    QPushButton {
                        background: #166534; color: #bbf7d0; border: 1px solid #15803d;
                        border-radius: 4px; padding: 5px 9px; font-size: 8pt; font-weight: 600;
                    }
                """)
            else:
                pbtn.setStyleSheet("""
                    QPushButton {
                        background: #1e293b; color: #94a3b8; border: 1px solid #334155;
                        border-radius: 4px; padding: 5px 9px; font-size: 8pt; font-weight: 600;
                    }
                    QPushButton:hover {
                        background: #334155; color: #ffffff;
                    }
                """)

        self.btn_prev.setEnabled(self.current_index > 0)
        self.btn_next.setEnabled(self.current_index < len(self.stage_specs) - 1)

    def _jump_to_stage(self, index: int):
        self.current_index = index
        self._update_stage_view()

    def _prev_stage(self):
        if self.current_index > 0:
            self.current_index -= 1
            self._update_stage_view()

    def _next_stage(self):
        if self.current_index < len(self.stage_specs) - 1:
            self.current_index += 1
            self._update_stage_view()

    def _toggle_slideshow(self):
        if self.is_playing:
            self.timer.stop()
            self.is_playing = False
            self.btn_play.setText("▶  Play Slideshow")
        else:
            if self.current_index >= len(self.stage_specs) - 1:
                self.current_index = 0
                self._update_stage_view()
            self.timer.start()
            self.is_playing = True
            self.btn_play.setText("⏸  Pause Slideshow")

    def _advance_slideshow(self):
        if self.current_index < len(self.stage_specs) - 1:
            self.current_index += 1
            self._update_stage_view()
        else:
            # Reached Stage 7: stop cleanly without infinite repeating
            self.timer.stop()
            self.is_playing = False
            self.btn_play.setText("▶  Replay Slideshow")

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.btn_fullscreen.setText("⛶ Fullscreen")
        else:
            self.showFullScreen()
            self.btn_fullscreen.setText("⛶ Exit Fullscreen")

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Space:
            self._toggle_slideshow()
        elif key in (Qt.Key_Left, Qt.Key_Up):
            self._prev_stage()
        elif key in (Qt.Key_Right, Qt.Key_Down):
            self._next_stage()
        elif key in (Qt.Key_F11, Qt.Key_F):
            self._toggle_fullscreen()
        elif key == Qt.Key_Escape:
            if self.isFullScreen():
                self.showNormal()
                self.btn_fullscreen.setText("⛶ Fullscreen")
            else:
                self.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


PipelineStagesDialog = PipelineSlideshowDialog


class BloodCellCounterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Microscopic Blood Cell Counter and Anomaly Detector")
        self.setWindowIcon(QIcon(asset_path("Main app icon.png")))

        # State variables
        self.current_image_path = None
        self.current_bgr_image = None
        self.current_pipeline_result = None
        self.selected_cell_id = None

        # Video state
        self.video_capture = None
        self.video_timer = QTimer()
        self.video_timer.timeout.connect(self.process_video_frame)
        self.is_video_playing = False
        self.video_total_frames = 0
        self.video_current_frame = 0
        self.last_frame_time = 0
        self.stage_presentation_index = -1
        self.stage_presentation_timer = QTimer(self)
        self.stage_presentation_timer.setInterval(1500)
        self.stage_presentation_timer.timeout.connect(self.advance_stage_presentation)

        self.init_ui()
        self.setMinimumSize(1100, 700)
        self.resize(1360, 860)

    def init_ui(self):
        central_widget = ScientificBackgroundWidget()
        central_widget.setObjectName("appRoot")
        central_widget.setStyleSheet("""
            QWidget#appRoot, QWidget#mainPageContent {
                background: transparent;
                color: #0f172a;
                font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Segoe UI Variable", Roboto, sans-serif;
                font-size: 9pt;
            }
            QFrame#headerPanel, QFrame#toolbarPanel, QFrame#metricsPanel,
            QFrame#workspacePanel, QFrame#pipelinePanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
            QLabel#eyebrow {
                color: #8b1d28;
                font-size: 7.5pt;
                font-weight: 700;
                letter-spacing: 0.5px;
            }
            QLabel#pageTitle {
                color: #0f172a;
                font-size: 15.5pt;
                font-weight: 700;
            }
            QLabel#projectStudent {
                color: #0f172a;
                font-size: 9pt;
                font-weight: 600;
            }
            QLabel#projectCollege {
                color: #64748b;
                font-size: 8.5pt;
                font-weight: 500;
            }
            QLabel#sectionTitle {
                color: #0f172a;
                font-size: 10pt;
                font-weight: 700;
            }
            QLabel#mutedText {
                color: #64748b;
                font-size: 8pt;
            }
            QLabel#modeBadge {
                background: #f1f5f9;
                color: #0f766e;
                border: 1px solid #cbd5e1;
                border-radius: 12px;
                padding: 6px 12px;
                font-weight: 600;
                font-size: 8pt;
            }
            QPushButton {
                background: #ffffff;
                color: #334155;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
                font-size: 8.5pt;
            }
            QPushButton:hover {
                background: #f8fafc;
                border-color: #94a3b8;
            }
            QPushButton#primaryButton {
                background: #0f172a;
                color: #ffffff;
                border: 1px solid #0f172a;
            }
            QPushButton#primaryButton:hover {
                background: #1e293b;
                border-color: #1e293b;
            }
            QPushButton#imageButton {
                background: #8b1d28;
                color: #ffffff;
                border: 1px solid #751721;
            }
            QPushButton#imageButton:hover {
                background: #a32230;
                border-color: #8b1d28;
            }
            QDoubleSpinBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px 6px;
                color: #0f172a;
                min-width: 62px;
                font-size: 8.5pt;
            }
            QDoubleSpinBox:focus {
                border-color: #0284c7;
            }
            QTabWidget::pane {
                border: 1px solid #e2e8f0;
                background: #ffffff;
                border-radius: 6px;
            }
            QTabBar::tab {
                background: #f8fafc;
                color: #64748b;
                border: 1px solid #e2e8f0;
                padding: 7px 18px;
                margin-right: 4px;
                min-width: 120px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                font-size: 8.5pt;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                color: #0f172a;
                border-bottom: 2px solid #2563eb;
                font-weight: 700;
            }
            QTableWidget {
                background: #ffffff;
                alternate-background-color: #f8fafc;
                color: #0f172a;
                border: 1px solid #e2e8f0;
                border-radius: 6px;
                gridline-color: #f1f5f9;
                selection-background-color: #e0f2fe;
                selection-color: #0369a1;
            }
            QHeaderView::section {
                background: #f8fafc;
                color: #475569;
                border: 0;
                border-bottom: 1px solid #cbd5e1;
                border-right: 1px solid #f1f5f9;
                padding: 6px 4px;
                font-weight: 600;
                font-size: 8.5pt;
            }
            QTableCornerButton::section {
                background: #f8fafc;
                border: 0;
                border-bottom: 1px solid #cbd5e1;
                border-right: 1px solid #f1f5f9;
            }
            QScrollArea {
                border: 0;
                background: transparent;
            }
            QScrollBar:vertical {
                background: #f1f5f9;
                width: 8px;
                margin: 2px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #cbd5e1;
                min-height: 24px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #94a3b8;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            QScrollBar:horizontal {
                background: #f1f5f9;
                height: 8px;
                margin: 2px;
                border-radius: 4px;
            }
            QScrollBar::handle:horizontal {
                background: #cbd5e1;
                min-width: 24px;
                border-radius: 4px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #94a3b8;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0;
            }
            QStatusBar {
                background: #ffffff;
                color: #475569;
                border-top: 1px solid #e2e8f0;
                font-size: 8.5pt;
                padding: 4px 10px;
            }
            QSplitter::handle {
                background: #f1f5f9;
                width: 6px;
            }
            QFrame#sideRail {
                background: transparent;
                border: 0;
            }
            QLabel#railBrand {
                color: #ffffff;
                font-size: 8.5pt;
                font-weight: 700;
                letter-spacing: 0.5px;
            }
            QLabel#railSection {
                color: #94a3b8;
                font-size: 7pt;
                font-weight: 700;
                letter-spacing: 0.5px;
            }
            QPushButton#navButton {
                background: transparent;
                color: #cbd5e1;
                border: 1px solid transparent;
                border-radius: 6px;
                text-align: left;
                padding: 8px 10px;
                font-size: 8.5pt;
                font-weight: 500;
            }
            QPushButton#navButton:hover {
                background: #281e26;
                color: #ffffff;
                border-color: #3d2d3b;
            }
            QPushButton#navActive {
                background: #8b1d28;
                color: #ffffff;
                border: 1px solid #a32230;
                border-radius: 6px;
                text-align: left;
                padding: 8px 10px;
                font-size: 8.5pt;
                font-weight: 700;
            }
        """)
        outer_layout = QHBoxLayout(central_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        self.main_page_scroll = QScrollArea(central_widget)
        self.main_page_scroll.setObjectName("mainPageScroll")
        self.main_page_scroll.setWidgetResizable(True)
        self.main_page_scroll.setFrameShape(QFrame.NoFrame)
        self.main_page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.main_page_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.main_page_scroll.setStyleSheet("background: transparent; border: 0;")
        main_page = QWidget()
        main_page.setObjectName("mainPageContent")
        self.main_page_scroll.setWidget(main_page)

        nav_rail = SidebarRail()
        nav_rail.setObjectName("sideRail")
        nav_rail.setFixedWidth(146)
        nav_layout = QVBoxLayout(nav_rail)
        nav_layout.setContentsMargins(10, 16, 10, 20)
        nav_layout.setSpacing(6)

        logo_mark = QLabel()
        logo_mark.setFixedSize(40, 40)
        logo_mark.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        logo_pix = QPixmap(asset_path("Main app icon.png"))
        if not logo_pix.isNull():
            logo_mark.setPixmap(logo_pix.scaled(40, 40, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        logo_mark.setStyleSheet("background: transparent; border: 0;")
        nav_layout.addWidget(logo_mark, alignment=Qt.AlignHCenter)

        brand_label = QLabel("BLOOD CELL\nCOUNTER")
        brand_label.setObjectName("railBrand")
        brand_label.setAlignment(Qt.AlignCenter)
        nav_layout.addWidget(brand_label)
        nav_layout.addSpacing(14)

        nav_section = QLabel("WORKSPACE")
        nav_section.setObjectName("railSection")
        nav_layout.addWidget(nav_section)

        def add_nav_button(symbol, text, callback, active=False):
            button = QPushButton(f"{symbol}  {text}")
            button.setObjectName("navActive" if active else "navButton")
            button.setMinimumHeight(36)
            button.setToolTip(text)
            button.clicked.connect(callback)
            nav_layout.addWidget(button)
            return button

        add_nav_button("⌂", "Analysis", lambda: self.main_page_scroll.verticalScrollBar().setValue(0), True)
        add_nav_button("▧", "Open image", self.on_open_image)
        add_nav_button("▷", "Open video", self.on_open_video)
        add_nav_button("▶", "Run pipeline", lambda: self.on_run_analysis(present_stages=True))
        add_nav_button("▤", "Export CSV", self.on_export_csv)
        nav_layout.addStretch(1)

        rail_divider = QFrame()
        rail_divider.setFixedHeight(1)
        rail_divider.setStyleSheet("background: #382a39; border: 0;")
        nav_layout.addWidget(rail_divider)
        offline_label = QLabel("MINI\n PROJECT")
        offline_label.setObjectName("railSection")
        offline_label.setAlignment(Qt.AlignCenter)
        offline_label.setStyleSheet("color: #94a3b8; font-size: 7pt; font-weight: 700;")
        nav_layout.addWidget(offline_label)

        institute_crest = QLabel()
        institute_crest.setFixedSize(96, 32)
        institute_crest.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        crest_pix = QPixmap(asset_path("Somaiya Vidyavihar Crest Logo.png"))
        if not crest_pix.isNull():
            institute_crest.setPixmap(crest_pix.scaled(90, 26, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        institute_crest.setAlignment(Qt.AlignCenter)
        institute_crest.setStyleSheet("background: #ffffff; border-radius: 4px; padding: 3px;")
        nav_layout.addWidget(institute_crest, alignment=Qt.AlignHCenter)
        nav_layout.addSpacing(4)

        outer_layout.addWidget(nav_rail)
        outer_layout.addWidget(self.main_page_scroll, 1)
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(main_page)
        main_layout.setContentsMargins(16, 14, 16, 12)
        main_layout.setSpacing(10)

        def add_panel_shadow(panel):
            shadow = QGraphicsDropShadowEffect(panel)
            shadow.setBlurRadius(12)
            shadow.setOffset(0, 2)
            shadow.setColor(QColor(15, 23, 42, 12))
            panel.setGraphicsEffect(shadow)

        # ---------------------------------------------------------------------
        # Header and project identity
        # ---------------------------------------------------------------------
        header_frame = QFrame()
        header_frame.setObjectName("headerPanel")
        header_frame.setAttribute(Qt.WA_StyledBackground, True)
        header_frame.setStyleSheet("""
            QFrame#headerPanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(18, 12, 18, 12)
        header_layout.setSpacing(16)

        title_vbox = QVBoxLayout()
        title_vbox.setSpacing(2)
        eyebrow_lbl = QLabel("DIGITAL HEMATOLOGY & MICROSCOPY ANALYSIS")
        eyebrow_lbl.setObjectName("eyebrow")
        title_lbl = QLabel("Microscopic Blood Cell Counter and Anomaly Detector")
        title_lbl.setObjectName("pageTitle")
        sub_lbl = QLabel(
            "Marker-controlled watershed segmentation and cellular morphology classification"
        )
        sub_lbl.setObjectName("mutedText")
        title_vbox.addWidget(eyebrow_lbl)
        title_vbox.addWidget(title_lbl)
        title_vbox.addWidget(sub_lbl)
        header_layout.addLayout(title_vbox)
        header_layout.addStretch()

        meta_box = QVBoxLayout()
        meta_box.setSpacing(2)
        meta_box.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        student_lbl = QLabel("Usman Sait  |  Roll No. 16  |  Div B  |  Batch T5")
        student_lbl.setObjectName("projectStudent")
        student_lbl.setAlignment(Qt.AlignRight)
        college_lbl = QLabel("K. J. Somaiya Institute of Technology")
        college_lbl.setObjectName("projectCollege")
        college_lbl.setAlignment(Qt.AlignRight)
        meta_box.addWidget(student_lbl)
        meta_box.addWidget(college_lbl)
        header_layout.addLayout(meta_box)

        self.mode_label = QLabel("Morphology rules · Offline CV")
        self.mode_label.setObjectName("modeBadge")
        header_layout.addWidget(self.mode_label, alignment=Qt.AlignVCenter)
        add_panel_shadow(header_frame)
        main_layout.addWidget(header_frame)

        # ---------------------------------------------------------------------
        # Image actions and processing parameters
        # ---------------------------------------------------------------------
        controls_frame = QFrame()
        controls_frame.setObjectName("toolbarPanel")
        controls_frame.setAttribute(Qt.WA_StyledBackground, True)
        controls_frame.setStyleSheet("""
            QFrame#toolbarPanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        controls_layout = QHBoxLayout(controls_frame)
        controls_layout.setContentsMargins(12, 8, 12, 8)
        controls_layout.setSpacing(8)

        self.btn_open_img = QPushButton("Open image")
        self.btn_open_img.setFixedWidth(106)
        self.btn_open_img.setToolTip("Choose a new input image")
        self.btn_open_img.setStyleSheet("""
            QPushButton {
                background: #8b1d28;
                color: #ffffff;
                border: 1px solid #751721;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
                font-size: 8.5pt;
            }
            QPushButton:hover {
                background: #a32230;
            }
        """)
        self.btn_open_img.clicked.connect(self.on_open_image)
        controls_layout.addWidget(self.btn_open_img)

        btn_outline_style = """
            QPushButton {
                background: #ffffff;
                color: #334155;
                border: 1px solid #cbd5e1;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
                font-size: 8.5pt;
            }
            QPushButton:hover {
                background: #f8fafc;
                border-color: #94a3b8;
            }
        """
        self.btn_open_vid = QPushButton("Open video")
        self.btn_open_vid.setFixedWidth(102)
        self.btn_open_vid.setStyleSheet(btn_outline_style)
        self.btn_open_vid.clicked.connect(self.on_open_video)
        controls_layout.addWidget(self.btn_open_vid)

        self.btn_run = QPushButton("Run Pipeline")
        self.btn_run.setFixedWidth(112)
        self.btn_run.setStyleSheet("""
            QPushButton {
                background: #0f172a;
                color: #ffffff;
                border: 1px solid #0f172a;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
                font-size: 8.5pt;
            }
            QPushButton:hover {
                background: #1e293b;
            }
        """)
        self.btn_run.clicked.connect(lambda: self.on_run_analysis(present_stages=True))
        controls_layout.addWidget(self.btn_run)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setFixedWidth(100)
        self.btn_export.setStyleSheet(btn_outline_style)
        self.btn_export.clicked.connect(self.on_export_csv)
        controls_layout.addWidget(self.btn_export)

        controls_layout.addStretch()

        clahe_lbl = QLabel("Contrast")
        clahe_lbl.setObjectName("mutedText")
        controls_layout.addWidget(clahe_lbl)
        self.spin_clahe = QDoubleSpinBox()
        self.spin_clahe.setRange(1.0, 5.0)
        self.spin_clahe.setSingleStep(0.5)
        self.spin_clahe.setValue(2.0)
        self.spin_clahe.setFixedWidth(74)
        self.spin_clahe.setStyleSheet("""
            QDoubleSpinBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px 6px;
                color: #0f172a;
                font-size: 8.5pt;
                font-weight: 600;
            }
        """)
        controls_layout.addWidget(self.spin_clahe)

        ws_lbl = QLabel("Peak ratio")
        ws_lbl.setObjectName("mutedText")
        controls_layout.addWidget(ws_lbl)
        self.spin_ws = QDoubleSpinBox()
        self.spin_ws.setRange(0.2, 0.8)
        self.spin_ws.setSingleStep(0.05)
        self.spin_ws.setValue(0.52)
        self.spin_ws.setFixedWidth(74)
        self.spin_ws.setStyleSheet("""
            QDoubleSpinBox {
                background: #ffffff;
                border: 1px solid #cbd5e1;
                border-radius: 4px;
                padding: 4px 6px;
                color: #0f172a;
                font-size: 8.5pt;
                font-weight: 600;
            }
        """)
        controls_layout.addWidget(self.spin_ws)
        add_panel_shadow(controls_frame)
        main_layout.addWidget(controls_frame)

        # ---------------------------------------------------------------------
        # Video controls (shown when a video is loaded)
        # ---------------------------------------------------------------------
        self.video_bar = QFrame()
        self.video_bar.setObjectName("toolbarPanel")
        self.video_bar.setAttribute(Qt.WA_StyledBackground, True)
        self.video_bar.setStyleSheet("""
            QFrame#toolbarPanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        vid_layout = QHBoxLayout(self.video_bar)
        vid_layout.setContentsMargins(10, 6, 10, 6)
        vid_layout.setSpacing(8)

        self.btn_vid_play = QPushButton("Play")
        self.btn_vid_play.setStyleSheet(btn_outline_style)
        self.btn_vid_play.clicked.connect(self.toggle_video_play)
        vid_layout.addWidget(self.btn_vid_play)

        self.btn_vid_stop = QPushButton("Stop")
        self.btn_vid_stop.setStyleSheet(btn_outline_style)
        self.btn_vid_stop.clicked.connect(self.stop_video)
        vid_layout.addWidget(self.btn_vid_stop)

        self.vid_slider = QSlider(Qt.Horizontal)
        self.vid_slider.sliderMoved.connect(self.seek_video_frame)
        vid_layout.addWidget(self.vid_slider)

        self.lbl_vid_status = QLabel("Frame: 0/0 | FPS: 0.0")
        self.lbl_vid_status.setObjectName("mutedText")
        vid_layout.addWidget(self.lbl_vid_status)

        self.lbl_vid_note = QLabel("<i>Note: Cell statistics reflect the currently displayed frame (non-cumulative).</i>")
        self.lbl_vid_note.setObjectName("mutedText")
        vid_layout.addWidget(self.lbl_vid_note)

        self.video_bar.hide()
        main_layout.addWidget(self.video_bar)

        # ---------------------------------------------------------------------
        # Summary cards (clean white cards, category color scheme)
        # ---------------------------------------------------------------------
        stats_frame = QFrame()
        stats_frame.setObjectName("metricsPanel")
        stats_frame.setAttribute(Qt.WA_StyledBackground, True)
        stats_frame.setStyleSheet("""
            QFrame#metricsPanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        stats_layout = QHBoxLayout(stats_frame)
        stats_layout.setContentsMargins(10, 8, 10, 8)
        stats_layout.setSpacing(10)

        def make_stat_box(title, count_id, color_hex, icon_name):
            box = QFrame()
            box.setObjectName(f"statBox_{count_id}")
            box.setAttribute(Qt.WA_StyledBackground, True)
            box.setStyleSheet(
                f"QFrame#statBox_{count_id} {{ "
                f"background: #ffffff; "
                f"border: 1px solid #e2e8f0; "
                f"border-left: 4px solid {color_hex}; "
                f"border-radius: 6px; "
                f"}}"
            )
            row = QHBoxLayout(box)
            row.setContentsMargins(12, 8, 12, 8)
            row.setSpacing(8)

            value_layout = QVBoxLayout()
            value_layout.setContentsMargins(0, 0, 0, 0)
            value_layout.setSpacing(2)

            t = QLabel(title.upper())
            t.setStyleSheet(
                "font-size: 7.5pt; font-weight: 600; color: #64748b; letter-spacing: 0.5px; border: 0; background: transparent;"
            )
            v = QLabel("0")
            v.setStyleSheet(
                f"font-size: 13pt; font-weight: 700; color: {color_hex}; border: 0; background: transparent; font-family: 'Segoe UI', sans-serif;"
            )
            value_layout.addWidget(t)
            value_layout.addWidget(v)

            icon = QLabel()
            icon.setFixedSize(28, 28)
            icon.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            icon.setScaledContents(True)
            pix = QPixmap(asset_path(icon_name))
            if not pix.isNull():
                icon.setPixmap(pix.scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            icon.setStyleSheet("background: transparent; border: 0;")

            row.addLayout(value_layout, 1)
            row.addWidget(icon, 0, Qt.AlignRight | Qt.AlignVCenter)
            return box, v

        # Results cards: green = Normal RBC, red = Abnormal RBC, blue = WBC, orange = Platelets, dark navy = Total
        self.stat_box_total, self.val_total = make_stat_box("Total cells", "total", "#0f172a", "AllCells.png")
        self.stat_box_rbc, self.val_rbc = make_stat_box("Normal RBC", "rbc", "#16a34a", "Glossy Red Blood Cell Icon.png")
        self.stat_box_abn, self.val_abn = make_stat_box("Abnormal RBC", "abn", "#dc2626", "Glossy Abnormal RBC.png")
        self.stat_box_wbc, self.val_wbc = make_stat_box("WBC (Leukocyte)", "wbc", "#2563eb", "Glossy Purple-Lobed White Blood Cell.png")
        self.stat_box_plt, self.val_plt = make_stat_box("Platelets", "plt", "#ea580c", "Glowing Orange Platelet Cell.png")

        stats_layout.addWidget(self.stat_box_total)
        stats_layout.addWidget(self.stat_box_rbc)
        stats_layout.addWidget(self.stat_box_abn)
        stats_layout.addWidget(self.stat_box_wbc)
        stats_layout.addWidget(self.stat_box_plt)

        add_panel_shadow(stats_frame)
        main_layout.addWidget(stats_frame)

        # ---------------------------------------------------------------------
        # Main workspace: image and feature inspector
        # ---------------------------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        img_container = QFrame()
        img_container.setObjectName("workspacePanel")
        img_container.setAttribute(Qt.WA_StyledBackground, True)
        img_container.setStyleSheet("""
            QFrame#workspacePanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        img_layout = QVBoxLayout(img_container)
        img_layout.setContentsMargins(12, 10, 12, 12)
        img_layout.setSpacing(8)

        img_header = QHBoxLayout()
        img_title = QLabel("Detection workspace")
        img_title.setObjectName("sectionTitle")
        img_header.addWidget(img_title)
        img_header.addStretch()
        self.stage_progress_lbl = QLabel("Select a cell to inspect its measurements")
        self.stage_progress_lbl.setObjectName("mutedText")
        self.stage_progress_lbl.setWordWrap(True)
        self.stage_progress_lbl.setMaximumWidth(320)
        img_header.addWidget(self.stage_progress_lbl)
        img_layout.addLayout(img_header)

        self.img_tabs = QTabWidget()
        self.lbl_overlay = ScaledImageLabel("Load an image to view the detection overlay")
        self.lbl_overlay.setAlignment(Qt.AlignCenter)
        self.lbl_overlay.setWordWrap(True)
        self.lbl_overlay.setMinimumSize(0, 0)
        self.lbl_overlay.setStyleSheet("background: #f8fafc; color: #64748b; border: 1px solid #e2e8f0; border-radius: 6px; font-size: 9.5pt;")
        self.lbl_overlay.mousePressEvent = self.on_image_clicked
        self.img_tabs.addTab(self.lbl_overlay, "Detection overlay")

        self.lbl_raw = ScaledImageLabel("Original image preview")
        self.lbl_raw.setAlignment(Qt.AlignCenter)
        self.lbl_raw.setWordWrap(True)
        self.lbl_raw.setMinimumSize(0, 0)
        self.lbl_raw.setStyleSheet("background: #f8fafc; color: #64748b; border: 1px solid #e2e8f0; border-radius: 6px; font-size: 9.5pt;")
        self.img_tabs.addTab(self.lbl_raw, "Original image")

        img_layout.addWidget(self.img_tabs)
        splitter.addWidget(img_container)
        add_panel_shadow(img_container)

        table_container = QFrame()
        table_container.setObjectName("workspacePanel")
        table_container.setAttribute(Qt.WA_StyledBackground, True)
        table_container.setStyleSheet("""
            QFrame#workspacePanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        table_layout = QVBoxLayout(table_container)
        table_layout.setContentsMargins(12, 10, 12, 12)
        table_layout.setSpacing(8)

        tbl_header = QHBoxLayout()
        tbl_title = QLabel("Cell feature inspector")
        tbl_title.setObjectName("sectionTitle")
        tbl_header.addWidget(tbl_title)
        tbl_header.addStretch()
        self.btn_stages = QPushButton("Stage details")
        self.btn_stages.setMaximumWidth(124)
        self.btn_stages.setStyleSheet(btn_outline_style)
        self.btn_stages.clicked.connect(self.on_show_stages)
        tbl_header.addWidget(self.btn_stages)
        table_layout.addLayout(tbl_header)

        self.table = QTableWidget()
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels([
            "ID", "Class", "Flag", "Reason", "Area",
            "Circularity", "Aspect", "Solidity", "Sat."
        ])
        table_header = self.table.horizontalHeader()
        table_header.setSectionResizeMode(QHeaderView.Interactive)
        for column, width in enumerate((32, 75, 48, 100, 52, 72, 54, 54, 44)):
            self.table.setColumnWidth(column, width)
        table_header.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setMinimumWidth(0)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self.on_table_selection_changed)
        table_layout.addWidget(self.table)

        # Selected Cell Feature Card
        self.cell_details_lbl = QLabel(
            "Select any cell row above or click directly on the detection overlay to inspect morphology measurements."
        )
        self.cell_details_lbl.setWordWrap(True)
        self.cell_details_lbl.setStyleSheet(
            "padding: 10px; background: #f8fafc; border: 1px solid #e2e8f0; "
            "border-radius: 6px; font-family: 'Consolas', 'Segoe UI', monospace; "
            "font-size: 8.5pt; color: #1e293b;"
        )
        table_layout.addWidget(self.cell_details_lbl)

        splitter.addWidget(table_container)
        splitter.setStretchFactor(0, 11)
        splitter.setStretchFactor(1, 10)
        splitter.setSizes([650, 580])
        add_panel_shadow(table_container)

        main_layout.addWidget(splitter, stretch=1)

        # ---------------------------------------------------------------------
        # Inline seven-stage processing visualizer
        # ---------------------------------------------------------------------
        pipeline_frame = QFrame()
        pipeline_frame.setObjectName("pipelinePanel")
        pipeline_frame.setAttribute(Qt.WA_StyledBackground, True)
        pipeline_frame.setStyleSheet("""
            QFrame#pipelinePanel {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 8px;
            }
        """)
        pipeline_layout = QVBoxLayout(pipeline_frame)
        pipeline_layout.setContentsMargins(12, 10, 12, 10)
        pipeline_layout.setSpacing(7)

        pipeline_header = QHBoxLayout()
        pipeline_title = QLabel("Processing pipeline")
        pipeline_title.setObjectName("sectionTitle")
        pipeline_header.addWidget(pipeline_title)
        pipeline_subtitle = QLabel("Live 7-stage digital image processing transformations")
        pipeline_subtitle.setObjectName("mutedText")
        pipeline_header.addWidget(pipeline_subtitle)
        pipeline_header.addStretch()
        self.pipeline_status_lbl = QLabel("Awaiting image analysis")
        self.pipeline_status_lbl.setObjectName("mutedText")
        pipeline_header.addWidget(self.pipeline_status_lbl)
        pipeline_layout.addLayout(pipeline_header)

        stage_specs = [
            ("1_original", "01  Acquisition", "Source image"),
            ("2_enhanced", "02  Pre-processing", "CLAHE contrast"),
            ("3_binary", "03  Segmentation", "Otsu threshold"),
            ("4_morph", "04  Morphological", "Cleaned mask"),
            ("5_distance", "05  Distance", "Euclidean relief"),
            ("6_watershed", "06  Watershed", "Basin markers"),
            ("7_overlay", "07  Classification", "Classified results")
        ]
        self.stage_cards = {}
        self.stage_image_labels = {}
        stage_row = QHBoxLayout()
        stage_row.setSpacing(6)
        for stage_key, stage_title, stage_caption in stage_specs:
            stage_card = QFrame()
            stage_card.setObjectName(f"stageCard_{stage_key}")
            stage_card.setAttribute(Qt.WA_StyledBackground, True)
            stage_card.setMinimumWidth(0)
            stage_card.setFixedHeight(118)
            stage_card.setStyleSheet(
                f"QFrame#stageCard_{stage_key} {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; }}"
            )
            stage_card_layout = QVBoxLayout(stage_card)
            stage_card_layout.setContentsMargins(6, 6, 6, 6)
            stage_card_layout.setSpacing(2)
            preview = ScaledImageLabel("Awaiting analysis")
            preview.setAlignment(Qt.AlignCenter)
            preview.setFixedHeight(64)
            preview.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            preview.setStyleSheet("background: #0f172a; color: #94a3b8; border: 0; border-radius: 4px; font-size: 7.5pt;")
            preview.setCursor(Qt.PointingHandCursor)
            preview.setToolTip(f"Inspect {stage_title} in detail")
            preview.mousePressEvent = lambda event, key=stage_key: self.open_stage_preview(key)
            title = QLabel(stage_title)
            title.setStyleSheet("color: #0f172a; border: 0; font-size: 8pt; font-weight: 700;")
            title.setAlignment(Qt.AlignCenter)
            title.setFixedHeight(18)
            caption = QLabel(stage_caption)
            caption.setStyleSheet("color: #64748b; border: 0; font-size: 7pt;")
            caption.setAlignment(Qt.AlignCenter)
            caption.setFixedHeight(16)
            stage_card_layout.addWidget(preview)
            stage_card_layout.addWidget(title)
            stage_card_layout.addWidget(caption)
            stage_row.addWidget(stage_card, 1)
            self.stage_cards[stage_key] = stage_card
            self.stage_image_labels[stage_key] = preview

        stage_container = QWidget()
        stage_container.setLayout(stage_row)
        stage_container.setMinimumWidth(0)
        stage_container.setStyleSheet("background: transparent;")
        stage_container.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        stage_scroll = QScrollArea()
        stage_scroll.setFixedHeight(132)
        stage_scroll.setWidgetResizable(True)
        stage_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        stage_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        stage_scroll.setStyleSheet("background: transparent; border: 0;")
        stage_scroll.setWidget(stage_container)
        pipeline_layout.addWidget(stage_scroll)
        add_panel_shadow(pipeline_frame)
        main_layout.addWidget(pipeline_frame)

        # Status Bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready  |  Offline computer vision")

    def on_open_image(self):
        self.stop_video()
        self.video_bar.hide()
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Microscopic Blood Smear Image", "",
            "Microscopy Images (*.jpg *.jpeg *.png *.bmp *.tif);;All Files (*)"
        )
        if filepath:
            self.load_image_file(filepath)

    def load_image_file(self, filepath: str, preloaded_image=None, pipeline_result=None):
        if preloaded_image is None:
            bgr, w, h, c, err = load_and_validate_image(filepath)
        else:
            bgr = preloaded_image
            h, w, c = bgr.shape
            err = None
        if err:
            QMessageBox.critical(self, "Image Error", err)
            return

        self.stage_presentation_timer.stop()
        self.current_image_path = filepath
        self.current_bgr_image = bgr
        self.status.showMessage(f"Loaded: {os.path.basename(filepath)} ({w}x{h}, {c} channels)")
        
        # Display raw image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.display_image_on_label(rgb, self.lbl_raw)

        if pipeline_result is None:
            self.on_run_analysis(present_stages=False)
            return

        self.current_pipeline_result = pipeline_result
        self.update_ui_with_results(pipeline_result)
        self.stage_progress_lbl.setText("Analysis ready - click Run Pipeline to present stages")
        self.status.showMessage(
            f"Analysis complete. Detected {pipeline_result['summary']['total_cells']} candidate cells."
        )

    def on_run_analysis(self, present_stages: bool = False):
        if self.current_bgr_image is None:
            QMessageBox.warning(self, "No Image Loaded", "Please load an image or video frame first.")
            return

        self.stage_presentation_timer.stop()
        clip = self.spin_clahe.value()
        ws_ratio = self.spin_ws.value()

        try:
            res = run_pipeline(
                self.current_bgr_image,
                clip_limit=clip,
                dist_thresh_ratio=ws_ratio
            )
            self.current_pipeline_result = res
            self.update_ui_with_results(res)
            self.stage_progress_lbl.setText("Analysis complete · Results ready")
            self.status.showMessage(f"Analysis complete. Detected {res['summary']['total_cells']} candidate cells.")

            if present_stages:
                self.open_stage_slideshow(auto_play=True)
        except Exception as e:
            QMessageBox.critical(self, "Processing Pipeline Error", f"An error occurred during segmentation:\n{str(e)}")

    def open_stage_slideshow(self, selected_stage=None, auto_play=False):
        if self.current_pipeline_result is None or 'stages' not in self.current_pipeline_result:
            QMessageBox.information(self, "No Analysis Performed", "Please run pipeline analysis on an image first.")
            return
        dlg = PipelineSlideshowDialog(
            self.current_pipeline_result['stages'],
            self,
            selected_stage=selected_stage,
            auto_play=auto_play
        )
        dlg.exec_()

    def set_stage_card_state(self, stage_key: str, state: str):
        card = self.stage_cards.get(stage_key)
        if not card:
            return
        card_id = card.objectName()
        if state == "active":
            card.setStyleSheet(
                f"QFrame#{card_id} {{ background: #eff6ff; border: 2px solid #2563eb; border-radius: 6px; }}"
            )
        elif state == "completed":
            card.setStyleSheet(
                f"QFrame#{card_id} {{ background: #ffffff; border: 1px solid #cbd5e1; border-top: 3px solid #16a34a; border-radius: 6px; }}"
            )
        else:
            card.setStyleSheet(
                f"QFrame#{card_id} {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; }}"
            )

    def start_stage_presentation(self, result: dict):
        self.current_pipeline_result = result
        self.stage_presentation_index = 0
        self.show_current_presentation_stage()
        self.stage_presentation_timer.start()

    def show_current_presentation_stage(self):
        stage_key, stage_title = STAGE_PRESENTATION[self.stage_presentation_index]
        stage_image = self.current_pipeline_result['stages'][stage_key]
        self.current_displayed_stage_key = stage_key
        self.img_tabs.setCurrentWidget(self.lbl_overlay)
        self.display_image_on_label(stage_image, self.lbl_overlay)
        self.stage_progress_lbl.setText(
            f"{stage_title}  |  {self.stage_presentation_index + 1} of {len(STAGE_PRESENTATION)}"
        )
        self.status.showMessage(stage_title)
        for idx, (key, _) in enumerate(STAGE_PRESENTATION):
            if idx < self.stage_presentation_index:
                self.set_stage_card_state(key, "completed")
            elif idx == self.stage_presentation_index:
                self.set_stage_card_state(key, "active")
            else:
                self.set_stage_card_state(key, "idle")

    def advance_stage_presentation(self):
        if self.stage_presentation_index + 1 < len(STAGE_PRESENTATION):
            self.stage_presentation_index += 1
            self.show_current_presentation_stage()
            return

        self.stage_presentation_timer.stop()
        total = self.current_pipeline_result['summary']['total_cells']
        self.stage_progress_lbl.setText("Stage 7 of 7 - Classification & Results - Complete")
        self.status.showMessage(f"Pipeline presentation complete. Detected {total} candidate cells.")
        for key, _ in STAGE_PRESENTATION:
            self.set_stage_card_state(key, "completed")
        if hasattr(self, "pipeline_status_lbl"):
            self.pipeline_status_lbl.setText("7 of 7 stages analyzed · Complete")

    def update_ui_with_results(self, res: dict):
        self.current_displayed_stage_key = None
        # 1. Update summary ribbons
        s = res['summary']
        self.val_total.setText(str(s['total_cells']))
        self.val_rbc.setText(f"{s['normal_rbc_count']} ({s['normal_rbc_pct']}%)")
        self.val_abn.setText(f"{s['abnormal_rbc_count']} ({s['abnormal_rbc_pct']}%)")
        self.val_wbc.setText(f"{s['wbc_count']} ({s['wbc_pct']}%)")
        self.val_plt.setText(f"{s['platelet_count']} ({s['platelet_pct']}%)")

        # 2. Display overlay
        self.display_image_on_label(res['overlay_rgb'], self.lbl_overlay)
        self.update_stage_previews(res.get('stages', {}))

        # 3. Populate feature inspector table
        self.table.blockSignals(True)
        records = res['records']
        self.table.setRowCount(len(records))

        for row_idx, r in enumerate(records):
            # ID
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(r['id'])))
            # Class
            cls_item = QTableWidgetItem(r['class'])
            if r['class'] == CLASS_NORMAL_RBC:
                cls_item.setForeground(QColor("#16a34a"))
            elif r['class'] == CLASS_ABNORMAL_RBC:
                cls_item.setForeground(QColor("#dc2626"))
            elif r['class'] == CLASS_WBC:
                cls_item.setForeground(QColor("#2563eb"))
            elif r['class'] == CLASS_PLATELET:
                cls_item.setForeground(QColor("#ea580c"))
            elif r['class'] == CLASS_UNKNOWN:
                cls_item.setForeground(QColor("#94a3b8"))
            self.table.setItem(row_idx, 1, cls_item)

            # Anomaly?
            anom_text = "YES" if r.get('anomaly', False) else "No"
            anom_item = QTableWidgetItem(anom_text)
            if r.get('anomaly', False):
                anom_item.setForeground(QColor("#dc2626"))
                anom_item.setFont(QFont("Segoe UI", 9, QFont.Bold))
            self.table.setItem(row_idx, 2, anom_item)

            # Reason
            self.table.setItem(row_idx, 3, QTableWidgetItem(r.get('anomaly_reason', '')))
            # Metrics
            self.table.setItem(row_idx, 4, QTableWidgetItem(str(r['area'])))
            self.table.setItem(row_idx, 5, QTableWidgetItem(str(r['circularity'])))
            self.table.setItem(row_idx, 6, QTableWidgetItem(str(r['aspect_ratio'])))
            self.table.setItem(row_idx, 7, QTableWidgetItem(str(r['solidity'])))
            self.table.setItem(row_idx, 8, QTableWidgetItem(str(r.get('mean_s', 0))))

        self.table.blockSignals(False)

    def update_stage_previews(self, stages: dict):
        has_any = False
        for stage_key, label in self.stage_image_labels.items():
            image = stages.get(stage_key)
            if image is None:
                label.clear()
                label.setText("Stage unavailable")
                self.set_stage_card_state(stage_key, "idle")
                continue
            label.set_image(image)
            self.set_stage_card_state(stage_key, "completed")
            has_any = True
        if hasattr(self, "pipeline_status_lbl"):
            self.pipeline_status_lbl.setText("7 of 7 stages ready · Click any card to inspect" if has_any else "Awaiting image analysis")

    def open_stage_preview(self, stage_key: str):
        self.open_stage_slideshow(selected_stage=stage_key, auto_play=False)

    def display_image_on_label(self, rgb_img: np.ndarray, label: QLabel):
        if rgb_img is None:
            return
        if isinstance(label, ScaledImageLabel):
            label.set_image(rgb_img)
            return
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb_img.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        scaled_pix = pix.scaled(label.width() - 4, label.height() - 4, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(scaled_pix)

    def on_show_stages(self):
        self.open_stage_slideshow(auto_play=False)

    def on_table_selection_changed(self):
        selected_rows = self.table.selectedItems()
        if not selected_rows or self.current_pipeline_result is None:
            return

        row = selected_rows[0].row()
        records = self.current_pipeline_result.get('records', [])
        if row < len(records):
            cell = records[row]
            self.selected_cell_id = cell['id']

            # Update detail card
            detail_text = (
                f"CELL AUDIT #{cell['id']}  [{cell['class']}]\n"
                f"• Anomaly Flag: {cell.get('anomaly', False)}  |  Reason: {cell.get('anomaly_reason', 'None')}\n"
                f"• Geometry: Area={cell['area']} px² | Perimeter={cell['perimeter']} px | Circularity={cell['circularity']:.4f}\n"
                f"• Morphology: Aspect Ratio={cell['aspect_ratio']:.3f} | Solidity={cell['solidity']:.4f} | Extent={cell['extent']:.4f}\n"
                f"• Color: Mean RGB=({cell['mean_r']}, {cell['mean_g']}, {cell['mean_b']}) | HSV=({cell['mean_h']}, {cell['mean_s']}, {cell['mean_v']})\n"
                f"• Bounding Box: x={cell['x']}, y={cell['y']}, w={cell['width']}, h={cell['height']} (Centroid: {cell['cx']}, {cell['cy']})"
            )
            self.cell_details_lbl.setText(detail_text)

            # Highlight cell on overlay with yellow focus box
            if not self.stage_presentation_timer.isActive():
                self.highlight_selected_cell(cell)

    def highlight_selected_cell(self, cell: dict):
        if self.current_pipeline_result is None:
            return
        base_overlay = self.current_pipeline_result['overlay_rgb'].copy()
        x, y, w, h = cell['x'], cell['y'], cell['width'], cell['height']
        
        # Yellow focus reticle
        cv2.rectangle(base_overlay, (max(0, x - 4), max(0, y - 4)),
                      (min(base_overlay.shape[1] - 1, x + w + 4), min(base_overlay.shape[0] - 1, y + h + 4)),
                      (255, 255, 0), 2)
        cv2.putText(base_overlay, f"SELECTED #{cell['id']}", (x, max(14, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)

        self.display_image_on_label(base_overlay, self.lbl_overlay)

    def on_image_clicked(self, event):
        """Allows clicking directly on the detection overlay to inspect the closest cell."""
        if self.current_pipeline_result is None or not self.lbl_overlay.pixmap():
            return

        pix = self.lbl_overlay.pixmap()
        lbl_w, lbl_h = self.lbl_overlay.width(), self.lbl_overlay.height()
        pix_w, pix_h = pix.width(), pix.height()

        # Compute scaling offsets
        offset_x = (lbl_w - pix_w) // 2
        offset_y = (lbl_h - pix_h) // 2

        click_x = event.pos().x() - offset_x
        click_y = event.pos().y() - offset_y

        if 0 <= click_x <= pix_w and 0 <= click_y <= pix_h:
            orig_h, orig_w = self.current_pipeline_result['overlay_rgb'].shape[:2]
            scale_x = orig_w / pix_w
            scale_y = orig_h / pix_h
            real_x = int(click_x * scale_x)
            real_y = int(click_y * scale_y)

            # Find closest cell centroid
            records = self.current_pipeline_result.get('records', [])
            if not records:
                return

            closest = min(records, key=lambda c: (c['cx'] - real_x)**2 + (c['cy'] - real_y)**2)
            dist = np.sqrt((closest['cx'] - real_x)**2 + (closest['cy'] - real_y)**2)

            if dist < 45:  # Within click tolerance
                # Select row in table
                for r_idx in range(self.table.rowCount()):
                    if self.table.item(r_idx, 0).text() == str(closest['id']):
                        self.table.selectRow(r_idx)
                        break

    def on_export_csv(self):
        if self.current_pipeline_result is None:
            QMessageBox.warning(self, "No Data", "Please run analysis on an image before exporting results.")
            return

        results_dir = os.path.join(os.path.dirname(__file__), "results")
        try:
            exported = export_results(
                self.current_pipeline_result.get('dataframe'),
                self.current_pipeline_result.get('summary'),
                output_dir=results_dir
            )
            QMessageBox.information(
                self, "Export Successful",
                f"Results exported successfully to:\n"
                f"• {exported['cell_csv']}\n"
                f"• {exported['summary_csv']}\n"
                f"• {exported['histogram']}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", f"Unable to write results:\n{str(e)}")

    # -------------------------------------------------------------------------
    # VIDEO STREAM PROCESSING
    # -------------------------------------------------------------------------
    def on_open_video(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Microscopic Blood Smear Video", "",
            "Video Files (*.mp4 *.avi *.mov);;All Files (*)"
        )
        if not filepath:
            return

        self.stage_presentation_timer.stop()
        self.stop_video()
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            QMessageBox.critical(self, "Video Error", f"Unable to open video stream: {filepath}")
            return

        self.video_capture = cap
        self.video_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_current_frame = 0
        self.vid_slider.setRange(0, max(1, self.video_total_frames - 1))
        self.vid_slider.setValue(0)
        self.video_bar.show()

        self.status.showMessage(f"Opened video: {os.path.basename(filepath)} ({self.video_total_frames} frames)")
        self.process_video_frame()

    def toggle_video_play(self):
        if self.video_capture is None:
            return
        if self.is_video_playing:
            self.video_timer.stop()
            self.is_video_playing = False
            self.btn_vid_play.setText("▶ Play")
        else:
            self.video_timer.start(50)  # ~20 FPS processing rate
            self.is_video_playing = True
            self.btn_vid_play.setText("⏸ Pause")

    def stop_video(self):
        self.video_timer.stop()
        self.is_video_playing = False
        self.btn_vid_play.setText("▶ Play")
        if self.video_capture:
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.video_current_frame = 0
            self.vid_slider.setValue(0)

    def seek_video_frame(self, position):
        if self.video_capture:
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            self.video_current_frame = position
            self.process_video_frame()

    def process_video_frame(self):
        if not self.video_capture or not self.video_capture.isOpened():
            return

        t0 = time.time()
        ret, frame = self.video_capture.read()
        if not ret:
            # Video reached end
            self.video_timer.stop()
            self.is_video_playing = False
            self.btn_vid_play.setText("▶ Play")
            self.status.showMessage("Video playback completed.")
            return

        self.video_current_frame = int(self.video_capture.get(cv2.CAP_PROP_POS_FRAMES))
        self.vid_slider.blockSignals(True)
        self.vid_slider.setValue(self.video_current_frame)
        self.vid_slider.blockSignals(False)

        # Process frame
        self.current_bgr_image = frame
        rgb_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.display_image_on_label(rgb_raw, self.lbl_raw)

        # Run pipeline
        try:
            res = run_pipeline(
                frame,
                clip_limit=self.spin_clahe.value(),
                dist_thresh_ratio=self.spin_ws.value()
            )
            self.current_pipeline_result = res
            self.update_ui_with_results(res)
        except Exception:
            pass

        t1 = time.time()
        fps = round(1.0 / max(0.001, (t1 - t0)), 1)
        self.lbl_vid_status.setText(f"Frame: {self.video_current_frame}/{self.video_total_frames} | Live FPS: {fps}")

def run_cli_analysis(image_path: str, output_dir: str = "results",
                     clip_limit: float = 2.0, dist_thresh_ratio: float = 0.52,
                     min_cell_area: int = 35, save_stages: bool = False):
    """
    Executes the 7-stage pipeline in headless CLI mode and prints clean formatted tables.
    """
    print("\n" + "=" * 74)
    print("🔬 MICROSCOPIC BLOOD CELL COUNTER & ANOMALY DETECTOR (OFFLINE CLI)")
    print("   Author: Usman Sait | Roll No. 16 | Div B | Batch T5")
    print("   College: K. J. Somaiya Institute of Technology | IVP Mini Project")
    print("=" * 74)

    bgr, w, h, c, err = load_and_validate_image(image_path)
    if err:
        print(f"❌ Error loading image: {err}")
        return False

    print(f"📁 Processing image: {image_path}")
    print(f"📐 Resolution:       {w}x{h} ({c} color channels)")
    print(f"⚙️  Parameters:       CLAHE={clip_limit}, Watershed Ratio={dist_thresh_ratio}, Min Area={min_cell_area} px²")
    print("-" * 74)

    t0 = time.time()
    res = run_pipeline(
        bgr,
        clip_limit=clip_limit,
        dist_thresh_ratio=dist_thresh_ratio,
        min_cell_area=min_cell_area
    )
    elapsed = time.time() - t0

    records = res['records']
    summary = res['summary']
    df = res['dataframe']
    overlay = res['overlay_rgb']
    stages = res['stages']

    # Display Category Summary Table
    print(f"✅ Detection completed in {elapsed:.3f} seconds.\n")
    print("┌────────────────────────────────────┬───────────┬──────────────┐")
    print("│ Cell Category                      │ Count     │ Percentage   │")
    print("├────────────────────────────────────┼───────────┼──────────────┤")
    print(f"│ Normal RBC (Erythrocyte)           │ {summary.get('normal_rbc_count', 0):<9} │ {summary.get('normal_rbc_pct', 0.0):>10.2f}% │")
    print(f"│ Abnormal / Irregular RBC Candidate │ {summary.get('abnormal_rbc_count', 0):<9} │ {summary.get('abnormal_rbc_pct', 0.0):>10.2f}% │")
    print(f"│ WBC (Leukocyte)                    │ {summary.get('wbc_count', 0):<9} │ {summary.get('wbc_pct', 0.0):>10.2f}% │")
    print(f"│ Platelet (Thrombocyte)             │ {summary.get('platelet_count', 0):<9} │ {summary.get('platelet_pct', 0.0):>10.2f}% │")
    print(f"│ Unknown / Sub-cellular Debris      │ {summary.get('unknown_count', 0):<9} │ {summary.get('unknown_pct', 0.0):>10.2f}% │")
    print("├────────────────────────────────────┼───────────┼──────────────┤")
    print(f"│ TOTAL DETECTED BASINS              │ {summary.get('total_cells', 0):<9} │      100.00% │")
    print("└────────────────────────────────────┴───────────┴──────────────┘")

    # Flagged Anomaly Details
    anomalies = [c for c in records if c.get('anomaly')]
    if anomalies:
        print(f"\n⚠️  Flagged Visual Morphology Candidates ({len(anomalies)} cells):")
        for anom in anomalies[:10]:
            print(f"   • Cell #{anom['id']}: Area={anom['area']}px², Circ={anom['circularity']:.3f}, AR={anom['aspect_ratio']:.2f} -> {anom.get('anomaly_reason')}")
        if len(anomalies) > 10:
            print(f"   ... and {len(anomalies) - 10} more (see cell_results.csv)")
    else:
        print("\n✨ No morphological anomalies flagged; all erythrocyte bounds normal.")

    # Export CSVs & Plots
    os.makedirs(output_dir, exist_ok=True)
    exported = export_results(df, summary, output_dir=output_dir)

    # Save overlaid BGR image
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    overlay_out_path = os.path.join(output_dir, "overlay_detected.jpg")
    cv2.imwrite(overlay_out_path, overlay_bgr)

    # Optionally save all 7 stages
    if save_stages:
        stages_dir = os.path.join(output_dir, "pipeline_stages")
        os.makedirs(stages_dir, exist_ok=True)
        for stage_name, stage_img in stages.items():
            stg_bgr = cv2.cvtColor(stage_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(stages_dir, f"{stage_name}.png"), stg_bgr)
        print(f"🔬 Saved 7 intermediate pipeline stages to: {stages_dir}")

    print("\n📊 Generated Output Artifacts:")
    print(f"   • Per-Cell Feature CSV:      {exported['cell_csv']}")
    print(f"   • Summary Category CSV:      {exported['summary_csv']}")
    print(f"   • Distribution Histograms:   {exported['histogram']}")
    print(f"   • Color-Coded Detection:     {overlay_out_path}")
    print("=" * 74 + "\n")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Microscopic Blood Cell Counter & Anomaly Detector - Desktop GUI & CLI"
    )
    parser.add_argument("--image", type=str, default=None, help="Path to input blood smear image file")
    parser.add_argument("--batch", type=str, default=None, help="Path to directory of smear images for batch processing")
    parser.add_argument("--output", type=str, default="results", help="Directory to save exported CSVs and plots")
    parser.add_argument("--clahe", type=float, default=2.0, help="CLAHE clip limit (default: 2.0)")
    parser.add_argument("--watershed", type=float, default=0.52, help="Watershed peak distance ratio (default: 0.52)")
    parser.add_argument("--min-area", type=int, default=35, help="Minimum cell area in pixels² (default: 35)")
    parser.add_argument("--save-stages", action="store_true", help="Save all 7 intermediate stage images")
    parser.add_argument("--cli", action="store_true", help="Force headless CLI mode (no GUI window)")
    parser.add_argument("--gui", action="store_true", help="Force PyQt5 Desktop GUI mode")
    parser.add_argument("--test", action="store_true", help="Run the automated test suite")

    args = parser.parse_args()

    # 1. Run Test Suite if requested
    if args.test:
        from test_suite import run_tests
        success = run_tests()
        sys.exit(0 if success else 1)

    # 2. Batch CLI Processing
    if args.batch:
        if not os.path.isdir(args.batch):
            print(f"❌ Error: Batch directory not found: {args.batch}")
            sys.exit(1)
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
        files = [os.path.join(args.batch, f) for f in sorted(os.listdir(args.batch)) if f.lower().endswith(valid_exts)]
        if not files:
            print(f"❌ No valid images found in {args.batch}")
            sys.exit(1)
        print(f"🚀 Batch processing {len(files)} blood smear images...")
        for idx, f in enumerate(files, 1):
            sub_out = os.path.join(args.output, f"sample_{idx}")
            run_cli_analysis(f, sub_out, args.clahe, args.watershed, args.min_area, args.save_stages)
        print(f"✨ Batch processing complete! Results saved to: {args.output}")
        sys.exit(0)

    # 3. Single Image CLI Processing
    if args.cli:
        img_path = args.image
        if not img_path:
            print("❌ Error: Provide an image with --image <path>.")
            sys.exit(1)
        if not os.path.exists(img_path):
            print(f"❌ Error: Image not found: {img_path}")
            sys.exit(1)
        success = run_cli_analysis(img_path, args.output, args.clahe, args.watershed, args.min_area, args.save_stages)
        sys.exit(0 if success else 1)

    # 4. Desktop PyQt5 GUI Mode
    can_run_gui = PYQT5_AVAILABLE
    if can_run_gui and sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        can_run_gui = False

    if can_run_gui or args.gui:
        if not PYQT5_AVAILABLE:
            print("❌ PyQt5 is not installed. Please run: pip install PyQt5")
            print("   Alternatively, run in headless CLI mode: python main.py --cli --image data/sample.jpg")
            sys.exit(1)
        app = QApplication(sys.argv)
        app.setStyle('Fusion')

        if args.image and os.path.exists(args.image):
            window = BloodCellCounterApp()
            window.load_image_file(args.image)
            window.show()
        else:
            splash = StartupSplash()
            splash.show()
            app.processEvents()

        sys.exit(app.exec_())
    else:
        print("❌ No graphical display available. Run with --cli --image <path_to_smear.jpg>.")
        sys.exit(1)


if __name__ == "__main__":
    main()
