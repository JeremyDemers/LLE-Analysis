import time
import os
from pathlib import Path
import cv2
import datetime
import torch
import torch.backends.cudnn as cudnn
import concurrent.futures
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import (check_img_size, check_imshow, non_max_suppression,
                           scale_coords, xyxy2xywh, set_logging, increment_path)
from utils.plots import plot_one_box
from utils.torch_utils import select_device, time_synchronized
from core.lleFunctions import (results_to_df, results_parsed_categories, save_images, remove_study_images,
                               remove_temp_excel_images, cv2_img_add_text, center_point, bottom_point, top_point,
                               crop_vial_from_coordinates, mtop_point, data_to_xlsx, zip_and_save_run,
                               is_rag_layer_ok_for_hplc, draw_line_and_add_text, env_value)
from openpyxl.drawing.image import Image as Imgx
from core.database_crud import file_data
from core.lleMail import send_mail
from dotenv import load_dotenv
from core.logger_config import configure_logger

load_dotenv()
# Set up logging
logger = configure_logger(__name__)


def detect(email='scientist@example.com', experiment_number='TEST-PLATE-1',
           vials=48):  # Will be called by go() in End Of Process section
    # variables for spreadsheet ----------------------------------------
    image_loc = ['00', 'C7', 'E7', 'G7', 'I7', 'K7', 'M7', 'O7', 'Q7',
                 'C11', 'E11', 'G11', 'I11', 'K11', 'M11', 'O11', 'Q11',
                 'C15', 'E15', 'G15', 'I15', 'K15', 'M15', 'O15', 'Q15',
                 'C19', 'E19', 'G19', 'I19', 'K19', 'M19', 'O19', 'Q19',
                 'C23', 'E23', 'G23', 'I23', 'K23', 'M23', 'O23', 'Q23',
                 'C27', 'E27', 'G27', 'I27', 'K27', 'M27', 'O27', 'Q27']
    # svg48_well_plate[image_count]
    svg48_well_plate = ['00', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8',
                        'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8',
                        'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8',
                        'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'D8',
                        'E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'E7', 'E8',
                        'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8']
    sheet_data, sheet_data_db, data_db = [], [], []
    row, row_original = 7, 7
    column = 2
    row_count, cell_total = 0, 0
    ml = 265
    ext = '.jpg'
    # end variables for spreadsheet ---------------------------------------
    # Delete images from previous run
    remove_temp_excel_images()
    remove_study_images()
    time.sleep(2)
    class_names = ['vial', 'good', 'bad', 'mtop', 'bottom', 'concave', 'convex', 'flat', 'clear', 'residue', 'rag']
    source, weights, view_img, save_txt, imgsz = (
        f'{os.getenv('FULL_IMAGES_PATH')}/', f'{os.getenv('WEIGHTS_PATH')}', True, True, 640)
    nosave = False  # do not save images/videos
    save_img = not nosave and not source.endswith('.txt')  # save inference images
    project = f'{os.getenv('BBOX_IMAGES_PATH')}/'  # save results to project
    device = os.getenv('PROCESSING_TYPE')  # cuda device, i.e. 0 or 0,1,2,3 or cpu
    print(f'device: {device}')
    bbox_image, mtype, sentiment = None, None, None
    ext = '.jpg'
    xl_image_path = env_value('XL_IMAGE_PATH', './excel/temp_images/')
    ml = 265  # number of pixels in 1 ml for this camera setup
    image_count = 1
    augment, webcam = False, False
    conf_threshold = 0.15  # object confidence threshold
    iou_threshold = 0.35  # IOU threshold for NMS
    # iou_threshold = 0.45  # IOU threshold for NMS

    # Directories
    save_dir = Path(increment_path(Path(project), exist_ok=True))  # increment run
    (save_dir if save_txt else save_dir).mkdir(parents=True, exist_ok=True)  # make dir

    # Initialize
    set_logging()
    device = select_device(device)
    half = device.type != 'cpu'  # half precision only supported on CUDA

    # Load model
    model = attempt_load(weights, map_location=device)  # load FP32 model
    stride = int(model.stride.max())  # model stride
    imgsz = check_img_size(imgsz, s=stride)  # check img_size

    if half:
        model.half()  # to FP16

    # Set Dataloader
    vid_path, vid_writer = None, None
    if webcam:
        view_img = check_imshow()
        cudnn.benchmark = True  # set True to speed up constant image size inference
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)

    # Get names and colors
    names = model.module.names if hasattr(model, 'module') else model.names
    # colors in BGR format
    colors = [[99, 21, 97], [274, 127, 52], [91, 20, 204], [98, 173, 0], [166, 121, 215], [133, 125, 17],
              [53, 77, 31], [186, 47, 140], [140, 87, 25], [70, 8, 112], [252, 18, 101]]

    # Run inference
    model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
    old_img_w = old_img_h = imgsz
    old_img_b = 1

    big_results_all = []
    """ main loop that process all of the images in the directory """
    for path, img, im0s, vid_cap in dataset:
        big_results = []
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()  # uint8 to fp16/32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Inference
        t1 = time_synchronized()
        with torch.no_grad():  # Calculating gradients would cause a GPU memory leak
            pred = model(img, augment=augment)[0]
        t2 = time_synchronized()

        # Apply NMS
        pred = non_max_suppression(pred, conf_threshold, iou_threshold, classes=None, agnostic=False)
        t3 = time_synchronized()

        """ Process detections """
        for i, det in enumerate(pred):  # detections per image
            if webcam:  # batch_size >= 1
                p, s, im0, frame = path[i], '%g: ' % i, im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            markup_frame = im0.copy()
            full_image = im0.copy()
            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # img.jpg
            image_num = f'{image_count:06d}'
            txt_path = str(xl_image_path + image_num) + ('' if dataset.mode == 'image' else f'_{frame}')  # img.txt
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()  # detections per class
                    s += f"{n} {class_names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (class_names[int(cls)], *xywh, conf)  # label format
                        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(f'{line[0]} {line[5]:.2f} {x1} {y1} {x2} {y2}' + '\n')

                        line = (class_names[int(cls)], *xywh, conf)
                        df_line = [line[0], f'{conf:.2f}', x1, y1, x2, y2]
                        big_results.append(df_line)

                    if save_img or view_img:  # Add bbox to image
                        if class_names[int(cls)] != 'vial':
                            label = f'{class_names[int(cls)]} {conf:.2f}'
                            plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=2)

            # Print time (inference + NMS)
            print(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference, ({(1E3 * (t3 - t2)):.1f}ms) NMS')

            df, temp, rag = results_to_df(big_results)
            big_results = [tuple(lst) for lst in big_results]
            big_results_all.append(big_results)
            mtype = None
            vol1, vol2, vol3, vol_rag = 0, 0, 0, 0
            # logger.info(f'\n***** {image_num}{ext} New Image ***** New Image ***** New Image *****')
            # logger.info(f'big_results: {big_results}')
            # logger.info(df)
            if big_results:
                parsed_categories = results_parsed_categories(df)
                label_bad, confidence_bad, tlx_bad, tly_bad, brx_bad, bry_bad, \
                    label_good, confidence_good, tlx_good, tly_good, brx_good, bry_good, \
                    label_vial, confidence_vial, tlx_vial, tly_vial, brx_vial, bry_vial, \
                    label_top, confidence_top, tlx_top, tly_top, brx_top, bry_top, \
                    label_flat, confidence_flat, tlx_flat, tly_flat, brx_flat, bry_flat, \
                    label_concave, confidence_concave, tlx_concave, tly_concave, brx_concave, bry_concave, \
                    label_convex, confidence_convex, tlx_convex, tly_convex, brx_convex, bry_convex, \
                    label_residue, confidence_residue, tlx_residue, tly_residue, brx_residue, bry_residue, \
                    label_rag, confidence_rag, tlx_rag, tly_rag, brx_rag, bry_rag, \
                    label_bottom, confidence_bottom, tlx_bottom, tly_bottom, brx_bottom, bry_bottom = parsed_categories

                sentiment = max((float(confidence_good), 'good'), (float(confidence_bad), 'bad'))[1]

                if rag:
                    logger.info(f'rag: {rag}')
                else:
                    logger.info('no rag')
                # Print time (inference + NMS)
                logger.info(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference, ({(1E3 * (t3 - t2)):.1f}ms) NMS')

                good_for_hplc, top_x, top_y, bottom_x, bottom_y, meniscus_y = 0, 0, 0, 0, 0, 0
                top_x, top_y = mtop_point(tlx_top, tly_top, brx_top, bry_top)
                bottom_x, bottom_y = top_point(tlx_bottom, tly_bottom, brx_bottom, bry_bottom)

                logger.info(f'confidence_rag: {float(confidence_rag)}  confidence_top {confidence_top}')
                if rag == 1 and confidence_top:
                    good_for_hplc = is_rag_layer_ok_for_hplc(tly_rag, bry_rag, tly_bottom, bry_bottom, bry_top)
                    if good_for_hplc:
                        mtype = 'rag'
                        l1 = tly_rag - top_y
                        vol1 = round(l1 / ml, 4)
                        l2 = (bottom_y - 2) - bry_rag
                        vol2 = round(l2 / ml, 4)
                        l_rag = bry_rag - tly_rag
                        vol_rag = round(l_rag / ml, 4)
                        vol3 = round(vol1 + vol2 + vol_rag, 4)
                        # logger.info(f'vol1 {vol2}  vol_rag {vol_rag}  vol2 {vol2}')
                        logger.info(f'Good for HPLC!\n')
                    else:
                        logger.info(f'No HPLC for you :o(  mtype:{mtype}\n')
                        mtype = 'failed'
                        markup_frame = cv2_img_add_text(markup_frame, f'FAILED', 300, 130, (173, 36, 68), text_size=40)

                elif not rag and not mtype and \
                        max([(float(confidence_flat), 'flat'), (float(confidence_concave), 'concave'),
                             (float(confidence_convex), 'convex')])[0] > 0:
                    # Get positions for the meniscus
                    sentiment = 'good'
                    mtype = max([(float(confidence_flat), 'flat'), (float(confidence_concave), 'concave'),
                                 (float(confidence_convex), 'convex')])[1]
                    if mtype == 'flat':
                        flat_x, flat_y = center_point(tlx_flat, tly_flat, brx_flat, bry_flat)
                        meniscus_x, meniscus_y = flat_x, flat_y
                    elif mtype == 'concave':
                        concave_x, concave_y = bottom_point(tlx_concave, tly_concave, brx_concave, bry_concave)
                        meniscus_x, meniscus_y = concave_x, concave_y
                    elif mtype == 'convex':
                        convex_x, convex_y = top_point(tlx_convex, tly_convex, brx_convex, bry_convex)
                        convex_y += 3
                        meniscus_x, meniscus_y = convex_x, convex_y

                    l1 = meniscus_y - top_y
                    vol1 = round(l1 / ml, 4)
                    l2 = (bottom_y - 2) - meniscus_y
                    vol2 = round(l2 / ml, 4)
                    vol3 = round(vol1 + vol2, 4)
                else:
                    mtype = 'failed'
                    sentiment = 'bad'
                    top_x, top_y = mtop_point(tlx_top, tly_top, brx_top, bry_top)
                    # logger.info(f'bad: {top_x}, {top_y} {tlx_top}, {tly_top}, {brx_top}, {bry_top}')
                    bottom_x, bottom_y = center_point(tlx_bottom, tly_bottom, brx_bottom, bry_bottom)
                    # write failed on image -------------
                    markup_frame = cv2_img_add_text(markup_frame, f'FAILED', 300, 130, (173, 36, 68), text_size=40)

                # logger.info(f'MTYPE: {mtype}--------------')
                # Measurement Lines -----------------
                # Label the Lines -------------------
                if mtype != 'failed':
                    if mtype != 'rag':
                        markup_frame = draw_line_and_add_text(markup_frame, top_y, f'vol: {vol1:.4f}ml')
                        markup_frame = draw_line_and_add_text(markup_frame, meniscus_y, f'vol: {vol2:.4f}ml')
                        markup_frame = draw_line_and_add_text(markup_frame, bottom_y - 2)
                    elif rag == 1 and good_for_hplc:
                        markup_frame = draw_line_and_add_text(markup_frame, top_y, f'vol: {vol1:.4f}ml')
                        markup_frame = draw_line_and_add_text(markup_frame, tly_rag, f'rag: {vol_rag:.4f}ml')
                        markup_frame = draw_line_and_add_text(markup_frame, bry_rag, f'vol: {vol2:.4f}ml')
                        markup_frame = draw_line_and_add_text(markup_frame, bottom_y - 2)
            else:
                tlx_vial, tly_vial, brx_vial, bry_vial = None, None, None, None

            cropped_frame = crop_vial_from_coordinates(markup_frame, tlx_vial, tly_vial, brx_vial, bry_vial)
            image_num = f'{image_count:06d}'
            image_name = f'{xl_image_path}{image_num}{ext}'
            save_images(image_num, ext, image_name, cropped_frame, im0)

            # Save results (image with detections)
            if save_img:
                if dataset.mode == 'image':  # Using this 99.9% of time
                    # cv2.imwrite(save_path, im0)
                    pass

                else:  # 'video' or 'stream'
                    if vid_path != save_path:  # new video
                        vid_path = save_path
                        if isinstance(vid_writer, cv2.VideoWriter):
                            vid_writer.release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                        vid_writer.write(im0)

        """ START generate data for spreadsheet for this vial """
        if column > 17:
            column = 2
            row = row_original + 4
            row_original = row_original + 4

        if mtype == 'failed':
            vol1, vol2, vol3 = 0, 0, 0

        # The volume of the rag layer and bottom later are added together to the top needle height can be calculated
        if mtype == 'rag':
            vol2 = vol2 + vol_rag

        vial_data = (vol1, vol2, vol3, mtype)  # tuple for list array
        sheet_db_gather = []
        for val in vial_data:
            sheet_data.append([row, column, val])
            sheet_db_gather.append([row, column, val])
            row += 1
            row_count += 1
            cell_total += 1

            if row_count % 4 == 0 and image_count < 49:
                row_count = 0
                row = row - 4
                column += 2
                img = Imgx(f'{xl_image_path}{image_num}{ext}')
                img.anchor = image_loc[image_count]
                logger.info(
                    f'img.anchor: {img.anchor} image_count: {image_count} image name:{image_num}{ext} cell_total: {cell_total}')
                image_num = f'{image_count:06d}'
                image_name = f'{xl_image_path}{image_num}{ext}'
                sheet_data.append([img.anchor, image_name])
                # END generate data for spreadsheet for this vial -------------------

        if sentiment == 'good':
            data_db.append((experiment_number, svg48_well_plate[image_count], vol1, vol2, datetime.datetime.now()))

        image_count += 1

    with concurrent.futures.ThreadPoolExecutor() as executor:
        zip_files = executor.submit(zip_and_save_run)
        logger.info('Zipping...')
        zip_full_images, zip_bbox_images = zip_files.result()

    # Send the email, Excel spreadsheet and zipped images
    if len(sheet_data) > 0:
        efile = data_to_xlsx(sheet_data, experiment_number)
        send_mail(env_value('EMAIL_SENDER', 'lle-analysis@example.com'), email, efile, zip_full_images,
                  zip_bbox_images, os.getenv('EMAIL_SERVER_PORT'), os.getenv('EMAIL_SERVER'))

    file_data(data_db, experiment_number)

    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('*.txt')))} labels saved to {save_dir}" if save_txt else ''


if __name__ == '__main__':
    with torch.no_grad():
        detect()
