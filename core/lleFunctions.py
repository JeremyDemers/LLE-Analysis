#!/usr/bin/env python3
# Author Jeremy Demers

import os
import re
import shutil
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tomllib
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as Imgx
from PIL import Image, ImageDraw, ImageFont

from core.logger_config import configure_logger

# Set up logging
logger = configure_logger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


def project_path(value, default):
    """Resolve a configured path relative to the repository root."""
    path = Path(value or default).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def env_value(name, default=None):
    """Read an uppercase setting while accepting legacy lowercase names."""
    return os.getenv(name) or os.getenv(name.lower(), default)


def env_path(name, default):
    return project_path(env_value(name), default)


def _write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image to {path}")


def _safe_experiment_id(value):
    if ".." in value or not EXPERIMENT_ID_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid experiment ID: {value!r}")
    return value


def results_to_df(res):
    rag = 0
    if res:
        good = 0
        bad = 0
        temp = ""
        """
         Good Example:
                  label  confidence    tlx    tly    brx    bry
         label
         bottom  bottom    0.843076  191.0  316.0  343.0  337.0
         flat      flat    0.829913  194.0  258.0  356.0  270.0
         good      good    0.751536  152.0   50.0  358.0  366.0
         mtop      mtop    0.677795  224.0  305.0  353.0  342.0
         vial      vial    0.778978  141.0   48.0  359.0  371.0

         Bad Example:
                  label  confidence    tlx    tly    brx    bry
         label
         bad        bad    0.860445  218.0   88.0  392.0  403.0
         convex  convex    0.820069  242.0  247.0  377.0  274.0
         flat      flat    0.814198  216.0  309.0  388.0  323.0
         vial      vial    0.823869  136.0   84.0  365.0  388.0
        """

        df = pd.DataFrame(
            res, columns=["label", "confidence", "tlx", "tly", "brx", "bry"]
        )
        dups = df.pivot_table(index=["label"], aggfunc="size")

        if "rag" in dups:
            rag = dups["rag"]

        if "good" in dups:
            good = dups["good"]

        if "bad" in dups:
            bad = dups["bad"]

        if good > bad:
            temp = "good"
        elif good < bad:
            temp = "bad"
        elif good == bad:
            temp = "good"

    else:
        temp = "bad"
        df = pd.DataFrame()

    return df, temp, rag


def res_parse_for_category(args):
    label = args[0]["label"]
    confidence = args[0]["confidence"]
    tlx = args[0]["tlx"]
    tly = args[0]["tly"]
    brx = args[0]["brx"]
    bry = args[0]["bry"]
    return label, confidence, tlx, tly, brx, bry


def results_parsed_categories(df):
    # if len(df.loc[df['label'] == 'WHATEVER']) == 0 then the object was not found.
    #          label  confidence    tlx    tly    brx    bry
    #           vial    0.778978  141.0   48.0  359.0  371.0

    bad = df.loc[df["label"] == "bad"]
    if len(bad) > 0:
        bad = bad.to_dict("records")
        label_bad, con_bad, tlx_bad, tly_bad, brx_bad, bry_bad = res_parse_for_category(
            bad
        )
    else:
        label_bad, con_bad, tlx_bad, tly_bad, brx_bad, bry_bad = "bad", 0, 0, 0, 0, 0

    good = df.loc[df["label"] == "good"]
    if len(good) > 0:
        good = good.to_dict("records")
        label_good, con_good, tlx_good, tly_good, brx_good, bry_good = (
            res_parse_for_category(good)
        )
    else:
        label_good, con_good, tlx_good, tly_good, brx_good, bry_good = (
            "good",
            0,
            0,
            0,
            0,
            0,
        )

    vial = df.loc[df["label"] == "vial"]
    if len(vial) > 0:
        vial = vial.to_dict("records")
        label_vial, con_vial, tlx_vial, tly_vial, brx_vial, bry_vial = (
            res_parse_for_category(vial)
        )
    else:
        label_vial, con_vial, tlx_vial, tly_vial, brx_vial, bry_vial = (
            "vial",
            0,
            0,
            0,
            0,
            0,
        )

    mtop = df.loc[df["label"] == "mtop"]
    if len(mtop) > 0:
        mtop = mtop.to_dict("records")
        label_top, con_top, tlx_top, tly_top, brx_top, bry_top = res_parse_for_category(
            mtop
        )
        tly_top = tly_top + 1
    else:
        label_top, con_top, tlx_top, tly_top, brx_top, bry_top = "mtop", 0, 0, 0, 0, 0

    flat = df.loc[df["label"] == "flat"]
    if len(flat) > 0:
        flat = flat.to_dict("records")
        label_flat, con_flat, tlx_flat, tly_flat, brx_flat, bry_flat = (
            res_parse_for_category(flat)
        )
    else:
        label_flat, con_flat, tlx_flat, tly_flat, brx_flat, bry_flat = (
            "flat",
            0,
            0,
            0,
            0,
            0,
        )

    concave = df.loc[df["label"] == "concave"]
    if len(concave) > 0:
        concave = concave.to_dict("records")
        label_conc, con_conc, tlx_conc, tly_conc, brx_conc, bry_conc = (
            res_parse_for_category(concave)
        )
    else:
        label_conc, con_conc, tlx_conc, tly_conc, brx_conc, bry_conc = (
            "concave",
            0,
            0,
            0,
            0,
            0,
        )

    convex = df.loc[df["label"] == "convex"]
    if len(convex) > 0:
        convex = convex.to_dict("records")
        label_conv, con_conv, tlx_conv, tly_conv, brx_conv, bry_conv = (
            res_parse_for_category(convex)
        )
    else:
        label_conv, con_conv, tlx_conv, tly_conv, brx_conv, bry_conv = (
            "convex",
            0,
            0,
            0,
            0,
            0,
        )

    residue = df.loc[df["label"] == "residue"]
    if len(residue) > 0:
        residue = residue.to_dict("records")
        (
            label_residue,
            con_residue,
            tlx_residue,
            tly_residue,
            brx_residue,
            bry_residue,
        ) = res_parse_for_category(residue)
    else:
        (
            label_residue,
            con_residue,
            tlx_residue,
            tly_residue,
            brx_residue,
            bry_residue,
        ) = "residue", 0, 0, 0, 0, 0

    rag = df.loc[df["label"] == "rag"]
    if len(rag) > 0:
        rag = rag.to_dict("records")
        label_rag, con_rag, tlx_rag, tly_rag, brx_rag, bry_rag = res_parse_for_category(
            rag
        )
    else:
        label_rag, con_rag, tlx_rag, tly_rag, brx_rag, bry_rag = "rag", 0, 0, 0, 0, 0

    bottom = df.loc[df["label"] == "bottom"]
    if len(bottom) > 0:
        bottom = bottom.to_dict("records")
        label_bottom, con_bottom, tlx_bottom, tly_bottom, brx_bottom, bry_bottom = (
            res_parse_for_category(bottom)
        )

    else:
        label_bottom, con_bottom, tlx_bottom, tly_bottom, brx_bottom, bry_bottom = (
            "bottom",
            0,
            165,
            333,
            275,
            352,
        )

    return [
        label_bad,
        con_bad,
        tlx_bad,
        tly_bad,
        brx_bad,
        bry_bad,
        label_good,
        con_good,
        tlx_good,
        tly_good,
        brx_good,
        bry_good,
        label_vial,
        con_vial,
        tlx_vial,
        tly_vial,
        brx_vial,
        bry_vial,
        label_top,
        con_top,
        tlx_top,
        tly_top,
        brx_top,
        bry_top,
        label_flat,
        con_flat,
        tlx_flat,
        tly_flat,
        brx_flat,
        bry_flat,
        label_conc,
        con_conc,
        tlx_conc,
        tly_conc,
        brx_conc,
        bry_conc,
        label_conv,
        con_conv,
        tlx_conv,
        tly_conv,
        brx_conv,
        bry_conv,
        label_residue,
        con_residue,
        tlx_residue,
        tly_residue,
        brx_residue,
        bry_residue,
        label_rag,
        con_rag,
        tlx_rag,
        tly_rag,
        brx_rag,
        bry_rag,
        label_bottom,
        con_bottom,
        tlx_bottom,
        tly_bottom,
        brx_bottom,
        bry_bottom,
    ]


def mtop_point(tlx, tly, brx, bry):
    """Determine the bottom point of the bounding box values passed in"""
    bx = (tlx + brx) / 2
    by = bry
    return bx, by


def bottom_point(tlx, tly, brx, bry):
    """Determine the bottom point of the bounding box values passed in"""
    bx = (tlx + brx) / 2
    by = bry - 2
    return bx, by


def center_point(tlx, tly, brx, bry):
    """Determine the center point of the bounding box values passed in"""
    cx = (tlx + brx) / 2
    cy = (tly + bry) / 2
    return cx, cy


def top_point(tlx, tly, brx, bry):
    """Determine the top point of the bounding box values passed in"""
    tx = (tlx + brx) / 2
    ty = tly
    return tx, ty


def cv2_img_add_text(img, text, left, top, text_color=(255, 255, 255), text_size=14):
    if not isinstance(img, np.ndarray):
        raise TypeError("img must be a NumPy array")
    img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    try:
        font_style = ImageFont.truetype("DejaVuSans.ttf", text_size)
    except OSError:
        font_style = ImageFont.load_default()
    draw.text((left, top), text, text_color, font=font_style)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def crop_vial_from_coordinates(img, x1, y1, x2, y2):
    bad_image = False
    if not x1 and not x2:
        bad_image = True
        x1, y1, x2, y2 = 274, 42, 513, 575
    logger.info(f"crop_vial_from_coordinates x1, y1, x2, y2: {x1}, {y1}, {x2}, {y2}")
    """ Crop image for Excel spreadsheet """
    x1 = x1 - 1
    x2 = x2 + 39
    h2 = int(y2 - y1)
    w2 = int(x2 - x1)
    img = img[y1 : y1 + h2, x1 : x1 + w2]
    img = cv2.resize(img, None, fx=0.67, fy=0.67, interpolation=cv2.INTER_AREA)
    if bad_image:
        img = cv2_img_add_text(img, "Bad Image", 12, 140, (173, 36, 68), text_size=30)
    return img


def data_to_xlsx(sheet_data, expno):
    """Populate and save a copy of the Excel report template."""
    expno = _safe_experiment_id(expno)
    local_path = env_path("XL_LOCAL_PATH", "excel")
    local_path.mkdir(parents=True, exist_ok=True)
    wb = load_workbook(filename=local_path / "2ml_LLE_templateImages.xlsx")
    sheet = wb["Results"]
    for data in sheet_data:
        if len(data) == 3:
            row, column, val = data
            sheet.cell(row=row, column=column).value = val
        elif len(data) == 2:
            image_cell, image_path = data
            img = Imgx(image_path)
            sheet.add_image(img, image_cell)

    # filename with year month day hour minute second so no file will be overwritten
    dest_filename = datetime.now().strftime(f"{expno}_%Y%m%d_%H%M%S_LLE.xlsx")
    wb.save(filename=local_path / dest_filename)
    if expno[:4].upper() != "TEST":
        try:
            report_path = env_path("XL_PATH", "excel")
            report_path.mkdir(parents=True, exist_ok=True)
            wb.save(filename=report_path / dest_filename)
        except Exception as e:
            logger.warning("Could not save the secondary report copy: %s", e)

    return dest_filename


def dist_map(frame1, frame2):
    """outputs pythagorean distance between two frames for Motion Detection Area"""
    frame1_32 = np.float32(frame1)
    frame2_32 = np.float32(frame2)
    diff32 = frame1_32 - frame2_32
    norm32 = np.sqrt(
        diff32[:, :, 0] ** 2 + diff32[:, :, 1] ** 2 + diff32[:, :, 2] ** 2
    ) / np.sqrt(255**2 + 255**2 + 255**2)
    dist = np.uint8(norm32 * 255)
    return dist


def load_toml():
    with (PROJECT_ROOT / "config.toml").open("rb") as f:
        config = tomllib.load(f)
        return config


def remove_study_images():
    for file in env_path("BBOX_IMAGES_PATH", "excel/bbox_images").glob("*.jpg"):
        try:
            file.unlink()
        except OSError as e:
            logger.warning("Could not remove %s: %s", file, e)


def remove_full_images():
    for file in env_path("FULL_IMAGES_PATH", "excel/full_images").glob("*.jpg"):
        try:
            file.unlink()
        except OSError as e:
            logger.warning("Could not remove %s: %s", file, e)


def remove_temp_excel_images():
    directory = env_path("TEMP_IMAGES_PATH", "excel/temp_images")
    file_types = ["*.txt", "*.jpg"]
    for file_type in file_types:
        for file in directory.glob(file_type):
            try:
                file.unlink()
            except OSError as e:
                logger.warning("Could not remove %s: %s", file, e)


def save_image(image_num, ext, expno, full_image):
    expno = _safe_experiment_id(expno)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    image_markup_name = (
        env_path("FULL_IMAGES_PATH", "excel/full_images")
        / f"{timestamp}_{image_num}{ext}"
    )
    _write_image(image_markup_name, full_image)
    # Optionally save a second copy to an external archive location.
    sdc_path = env_value("SDC_IMAGES_PATH")
    if sdc_path:
        sdc_image_markup_name = project_path(sdc_path, "") / (
            f"{timestamp}_{image_num}_{expno}{ext}"
        )
        _write_image(sdc_image_markup_name, full_image)


def zip_and_save_run():
    """Zip images fur future training or analysis"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    full_images = env_path("FULL_IMAGES_PATH", "excel/full_images")
    bbox_images = env_path("BBOX_IMAGES_PATH", "excel/bbox_images")
    temp_images = env_path("TEMP_IMAGES_PATH", "excel/temp_images")
    zip_full_images_name = full_images.parent / f"{full_images.name}_{timestamp}"
    zip_bbox_images_name = bbox_images.parent / f"{bbox_images.name}_{timestamp}"
    zip_temp_images_name = temp_images.parent / f"{temp_images.name}_{timestamp}"
    shutil.make_archive(str(zip_full_images_name), "zip", full_images)
    shutil.make_archive(str(zip_bbox_images_name), "zip", bbox_images)
    shutil.make_archive(str(zip_temp_images_name), "zip", temp_images)
    logger.info("Zipping Done 😊")
    return str(zip_full_images_name), str(zip_bbox_images_name)


def save_images(image_num, ext, image_name, cropped_frame, bbox_image):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    image_bbox_name = (
        env_path("BBOX_IMAGES_PATH", "excel/bbox_images")
        / f"{timestamp}_{image_num}{ext}"
    )
    _write_image(image_name, cropped_frame)
    _write_image(image_bbox_name, bbox_image)


REFERENCE_IMAGE_PATHS = tuple(
    PROJECT_ROOT / "match" / f"vial_no_stirrer_{suffix}.jpg" for suffix in "abcdef"
)


@lru_cache(maxsize=1)
def _reference_descriptors():
    """Load and describe the fixed vial references once per process."""
    sift = cv2.SIFT_create()
    descriptors = []
    for path in REFERENCE_IMAGE_PATHS:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Required vial reference image is missing: {path}")
        _, descriptor = sift.detectAndCompute(image, None)
        if descriptor is None:
            raise ValueError(f"No SIFT features found in vial reference image: {path}")
        descriptors.append(descriptor)
    return tuple(descriptors)


def detect_feature_similarities(img):
    """Return whether a frame resembles any calibrated vial reference."""
    if img is None:
        raise ValueError("Cannot compare an empty camera frame")

    sift = cv2.SIFT_create()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, incoming = sift.detectAndCompute(gray, None)
    if incoming is None:
        return False, 0

    matcher = cv2.FlannBasedMatcher(
        dict(algorithm=0, trees=3),
        dict(checks=100),
    )
    match_counts = []
    for reference in _reference_descriptors():
        pairs = matcher.knnMatch(incoming, reference, k=2)
        good = sum(
            1
            for pair in pairs
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
        )
        match_counts.append(good)

    best_match_count = max(match_counts, default=0)
    logger.debug("Best vial-reference match count: %s", best_match_count)
    return best_match_count > 20, best_match_count


def is_rag_layer_ok_for_hplc(y1r, y2r, y1b, y2b, y2t):
    """

    Args:
        y1r:
        y2r:
        y1b:
        y2b:
        y2t:

    Returns:

    """
    # bbox height_of_layer_mm <= 2 mm
    good = 0
    height_of_rag_layer_mm = (y2r - y1r) / 25
    top_of_rag_position = y1r
    bottom_of_rag_position = y2r
    top_layer_position = y2t
    bottom_layer_position = (y2b + y1b) / 2

    logger.info(f"height_of_rag_layer_mm: {height_of_rag_layer_mm}")
    top_clearance = (top_of_rag_position - top_layer_position) / 25
    bottom_clearance = (bottom_layer_position - bottom_of_rag_position) / 25
    logger.info("Top rag-layer clearance: %s mm", top_clearance)
    logger.info("Bottom rag-layer clearance: %s mm", bottom_clearance)

    if (
        height_of_rag_layer_mm <= 2
        and (bottom_layer_position - bottom_of_rag_position) / 25 >= 2
        and (top_of_rag_position - top_layer_position) / 25 >= 2
    ):
        good = 1

    return good


def draw_line_and_add_text(markup_frame, y, text=None, color=(173, 36, 68)):
    if text is not None:
        markup_frame = cv2_img_add_text(markup_frame, text, 270, y, (36, 73, 173))
    markup_frame = cv2.line(markup_frame, (0, int(y)), (450, int(y)), color, 1)
    return markup_frame
