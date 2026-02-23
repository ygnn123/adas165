import cv2
import numpy as np
from rknn.api import RKNN
from math import ceil
from itertools import product as product
import time
from playsound import playsound
import threading
import random




def letterbox_resize(image, size, bg_color):
    if isinstance(image, str):
        image = cv2.imread(image)

    target_width, target_height = size
    image_height, image_width, _ = image.shape

    # Calculate the adjusted image size
    aspect_ratio = min(target_width / image_width, target_height / image_height)
    new_width = int(image_width * aspect_ratio)
    new_height = int(image_height * aspect_ratio)

    # Use cv2.resize() for proportional scaling
    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # Create a new canvas and fill it
    result_image = np.ones((target_height, target_width, 3), dtype=np.uint8) * bg_color
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    result_image[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = image
    return result_image, aspect_ratio, offset_x, offset_y

def PriorBox(image_size):
    anchors = []
    min_sizes = [[16, 32], [64, 128], [256, 512]]
    steps = [8, 16, 32]
    feature_maps = [[ceil(image_size[0] / step), ceil(image_size[1] / step)] for step in steps]
    for k, f in enumerate(feature_maps):
        min_sizes_ = min_sizes[k]
        for i, j in product(range(f[0]), range(f[1])):
            for min_size in min_sizes_:
                s_kx = min_size / image_size[1]
                s_ky = min_size / image_size[0]
                dense_cx = [x * steps[k] / image_size[1] for x in [j + 0.5]]
                dense_cy = [y * steps[k] / image_size[0] for y in [i + 0.5]]
                for cy, cx in product(dense_cy, dense_cx):
                    anchors += [cx, cy, s_kx, s_ky]
    output = np.array(anchors).reshape(-1, 4)
    return output

def box_decode(loc, priors):
    variances = [0.1, 0.2]
    boxes = np.concatenate((
        priors[:, :2] + loc[:, :2] * variances[0] * priors[:, 2:],
        priors[:, 2:] * np.exp(loc[:, 2:] * variances[1])), axis=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes

def decode_landm(pre, priors):

    variances = [0.1, 0.2]
    landmarks = np.concatenate((
        priors[:, :2] + pre[:, :2] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 2:4] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 4:6] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 6:8] * variances[0] * priors[:, 2:],
        priors[:, :2] + pre[:, 8:10] * variances[0] * priors[:, 2:]
    ), axis=1)
    return landmarks

def nms(dets, thresh):
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]

    return keep

t = []

def alert(filename):
    print (len(threading.enumerate()))
    if len(threading.enumerate()) == 1:
        t = threading.Thread(target=playsound, args=(filename,), daemon=True)
        t.start()


if __name__ == '__main__':
    cap = cv2.VideoCapture(0)

    rknn_eye = RKNN(verbose=True)   
    rknn_eye.load_rknn("oce_net.rknn")
    rknn_eye.config(mean_values=[0.485, 0.456, 0.406], std_values=[0.229, 0.224, 0.225], target_platform='rk3588')
    rknn_eye.init_runtime(target="rk3588")

    rknn_retina = RKNN(verbose=True)   
    rknn_retina.load_rknn("RetinaFace.rknn")
    rknn_retina.init_runtime(target="rk3588")

    ret, img = cap.read()
    img_height, img_width, _ = img.shape
    model_height, model_width = (320, 320)

    open_eye_time = time.time()

    while (True):
        ret, img = cap.read()

        h,w,_ = img.shape

        letterbox_img, aspect_ratio, offset_x, offset_y = letterbox_resize(img, (model_height,model_width), 114)
        infer_img = letterbox_img[..., ::-1]  # 

        outputs = rknn_retina.inference(inputs=[infer_img])
        loc, conf, landmarks = outputs
        priors = PriorBox(image_size=(model_height, model_width))
        boxes = box_decode(loc.squeeze(0), priors)
        scale = np.array([model_width, model_height,
                          model_width, model_height])
        boxes = boxes * scale // 1  
        boxes[...,0::2] =np.clip((boxes[...,0::2] - offset_x) / aspect_ratio, 0, img_width)  #letterbox
        boxes[...,1::2] =np.clip((boxes[...,1::2] - offset_y) / aspect_ratio, 0, img_height) #letterbox
        scores = conf.squeeze(0)[:, 1]
        landmarks = decode_landm(landmarks.squeeze(
            0), priors)  # face keypoint data
        scale_landmarks = np.array([model_width, model_height, model_width, model_height,
                                    model_width, model_height, model_width, model_height,
                                    model_width, model_height])
        landmarks = landmarks * scale_landmarks // 1
        landmarks[...,0::2] = np.clip((landmarks[...,0::2] - offset_x) / aspect_ratio, 0, img_width) #letterbox
        landmarks[...,1::2] = np.clip((landmarks[...,1::2] - offset_y) / aspect_ratio, 0, img_height) #letterbox
        # ignore low scores
        inds = np.where(scores > 0.02)[0]
        boxes = boxes[inds]
        landmarks = landmarks[inds]
        scores = scores[inds]

        order = scores.argsort()[::-1]
        boxes = boxes[order]
        landmarks = landmarks[order]
        scores = scores[order]

        # NMS
        dets = np.hstack((boxes, scores[:, np.newaxis])).astype(
            np.float32, copy=False)
        keep = nms(dets, 0.5)
        dets = dets[keep, :]
        landmarks = landmarks[keep]
        dets = np.concatenate((dets, landmarks), axis=1)

      
        for data in dets:
            if data[4] < 0.8:
                continue
            data = list(map(int, data))
            cv2.rectangle(img, (data[0], data[1]),
                          (data[2], data[3]), (0, 0, 255), 2)

            fw = data[2]-data[0]
            fh = data[3]-data[1]

            # landmarks
            # cv2.circle(img, (data[5], data[6]), 1, (0, 0, 255), 5)
            # # cv2.circle(img, (data[7], data[8]), 1, (0, 255, 255), 5)
            # cv2.circle(img, (data[9], data[10]), 1, (255, 0, 255), 5)
            # cv2.circle(img, (data[11], data[12]), 1, (0, 255, 0), 5)
            # cv2.circle(img, (data[13], data[14]), 1, (255, 0, 0), 5)

            leye_centre = (data[5], data[6])
            reye_centre = (data[7], data[8])

            rx = int(reye_centre[0] - fw*0.18)
            ry = int(reye_centre[1] - fw*0.18)
            rw = int(fw*0.37)


            lx = int(leye_centre[0] - fw*0.18)
            ly = int(leye_centre[1] - fw*0.18)
            lw = int(fw*0.37)
            if (lx<0 or ly<0 or rx <0 or ry<0 or lx+rw > w or ly+rw>h or rx+rw>w or ry+rw>h):
                continue

            reye = img[ry:ry+rw, rx:rx+rw, :]
            leye = img[ly:ly+lw, lx:lx+lw, :]

            img1 = cv2.resize(reye, (48,48))
            img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            img1 = img1/255.0
            img1 = np.float16(img1)

            img2 = cv2.resize(leye, (48,48))
            img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
            img2 = img2/255.0
            img2 = np.float16(img2)

            src = np.stack([img1,img2])

            outputs = rknn_eye.inference(inputs=[src], data_format=['nchw'])

            if outputs[0][1][0] * 0.1<outputs[0][1][1]:
                open_eye_time = time.time()
                cv2.rectangle(img, (lx, ly), (lx+lw,ly+lw), (0, 255, 0), 2)
            else:
                cv2.rectangle(img, (lx, ly), (lx+lw,ly+lw), (0, 0, 255), 2)
            if outputs[0][0][0] * 0.1<outputs[0][0][1]:
                cv2.rectangle(img, (rx, ry), (rx+rw,ry+rw), (0, 255, 0), 2)
                open_eye_time = time.time()
            else:                
                cv2.rectangle(img, (rx, ry), (rx+rw,ry+rw), (0, 0, 255), 2)
    
            if (time.time() - open_eye_time) > 3:
                if random.random() > 0.5:
                    fa = "2.mp3"
                else:
                    fa = "3.mp3"

                alert(fa)


        cv2.imshow("165", img)
        ch = cv2.waitKey(1)
        if ch == 27:
            break
