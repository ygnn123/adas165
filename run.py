import cv2
import numpy as np
from rknn.api import RKNN
from math import ceil
from itertools import product as product
import time
from playsound import playsound
import threading
import random
import os
import multiprocessing
import matplotlib.pyplot as plt

global type_audio
global p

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

def playy(filename):
    playsound(filename)


def audio_run(filename, new_type_audio):
    global p
    global type_audio

    print (type_audio, new_type_audio)

    if type_audio == 0 and new_type_audio == 1:
        p.terminate()
        type_audio = 1

    if type_audio == 1 and new_type_audio == 0 and p.is_alive():
        type_audio = 0
        return


    if type_audio == 0 and not p.is_alive():
        # os.environ['DISPLAY'] = ':0'
        p = multiprocessing.Process(target=playy, args=("radio.mp3",))
        p.start()
        # t = threading.Thread(target=playsound, args=("radio.mp3",), daemon=True)
        # t.start()
    if type_audio == 1 and not p.is_alive():
        # os.environ['DISPLAY'] = ':0'
        p = multiprocessing.Process(target=playy, args=(filename,))
        p.start()
        # t = threading.Thread(target=playsound, args=(filename,), daemon=True)
        # t.start()

def buildGauss(frame, levels):
    pyramid = [frame]
    for level in range(levels):
        frame = cv2.pyrDown(frame)
        pyramid.append(frame)
    return pyramid

def reconstructFrame(pyramid, index, levels):
    filteredFrame = pyramid[index]
    for level in range(levels):
        filteredFrame = cv2.pyrUp(filteredFrame)
    filteredFrame = filteredFrame[:videoHeight, :videoWidth]
    return filteredFrame



if __name__ == '__main__':
    cap = cv2.VideoCapture(0)

    # cv2.namedWindow("165", cv2.WND_PROP_FULLSCREEN)          
    # cv2.setWindowProperty("165", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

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
    leye_isopen = 0
    reye_isopen = 0

    prev_frame_time = 0

    levels = 3
    alpha = 170
    minFrequency = 1.0
    maxFrequency = 2.0
    bufferSize = 150
    bufferIndex = 0
    bpmCalculationFrequency = 15
    bpmBufferIndex = 0
    bpmBufferSize = 10
    bpmBuffer = np.zeros((bpmBufferSize))


    firstFrame = np.zeros((128, 128, 3))
    firstGauss = buildGauss(firstFrame, levels+1)[levels]
    videoGauss = np.zeros((bufferSize, 16, 16, 3))
    fourierTransformAvg = np.zeros((bufferSize))

    frequencies = 25 * np.arange(bufferSize) / (1.0*bufferSize)
    mask = (frequencies >= minFrequency) & (frequencies <= maxFrequency)
    
    k=0
    type_audio = 0
    p = multiprocessing.Process(target=playy, args=("radio.mp3",))
    p.start()

    while (True):

        # new_frame_time = time.time()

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

        fwmax = -1
        ind = -1
        for i,_data in enumerate(dets):

            if _data[4] < 0.8:
                continue
            _data = list(map(int, _data))
            fw = _data[2]-_data[0]
            fh = _data[3]-_data[1]
            if fw > fwmax:
                fwmax = fw
                ind = i
        if ind != -1:

            data = list(map(int,dets[ind]))
            cv2.rectangle(img, (data[0], data[1]),
                          (data[2], data[3]), (0, 0, 255), 2)

            
            fw = data[2]-data[0]
            fh = data[3]-data[1]

            hb_frame = img[data[1] + int(fh*0.2):data[1] + fh//2, data[0] + int(fw*0.1): data[2] - int(fw*0.1), :]
            hb_frame = cv2.resize(hb_frame, (128,128))
            videoGauss[bufferIndex] = buildGauss(hb_frame, levels+1)[levels]
            fourierTransform = np.fft.fft(videoGauss, axis=0)

            fourierTransform[mask == False] = 0

            if bufferIndex % bpmCalculationFrequency == 0:
                k += 1
                for buf in range(bufferSize):
                    fourierTransformAvg[buf] = np.real(fourierTransform[buf]).mean()
                hz = frequencies[np.argmax(fourierTransformAvg)]
                bpm = 60.0 * hz
                bpmBuffer[bpmBufferIndex] = bpm
                bpmBufferIndex = (bpmBufferIndex + 1) % bpmBufferSize

            bufferIndex = (bufferIndex + 1) % bufferSize
            if k > bpmBufferSize:
                bpm = bpmBuffer.mean()                
                if bpm > 150 or bpm < 50:
                    cv2.putText(img, "BPM: %d" % bpmBuffer.mean(), (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                else:
                    cv2.putText(img, "BPM: %d" % bpmBuffer.mean(), (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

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
                leye_isopen = leye_isopen + 1 if leye_isopen < 10 else 10
                
            else:
                leye_isopen = leye_isopen - 1 if leye_isopen > 0 else 0
                
            if outputs[0][0][0] * 0.1<outputs[0][0][1]:
                reye_isopen = reye_isopen + 1 if reye_isopen < 10 else 10
                open_eye_time = time.time()
            else:
                reye_isopen = reye_isopen - 1 if reye_isopen > 0 else 0

            if leye_isopen >=5:
                open_eye_time = time.time()
                cv2.rectangle(img, (lx, ly), (lx+lw,ly+lw), (0, 255, 0), 2)
            else:
                cv2.rectangle(img, (lx, ly), (lx+lw,ly+lw), (0, 0, 255), 2)

            if reye_isopen >=5:
                open_eye_time = time.time()
                cv2.rectangle(img, (rx, ry), (rx+rw,ry+rw), (0, 255, 0), 2)
            else:
                cv2.rectangle(img, (rx, ry), (rx+rw,ry+rw), (0, 0, 255), 2)

            if (time.time() - open_eye_time) > 3:
                audio_run("0225.mp3", 1)
        
            else:
                audio_run("", 0)



        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # plt.imshow(img_rgb)
        # plt.show(block=False)
        cv2.imshow("165", img)
        ch = cv2.waitKey(1)
        if ch == 27:
            break

        # time_diff = new_frame_time - prev_frame_time
        # fps = 1 / time_diff
    
        # prev_frame_time = new_frame_time
        # print ("FPS: ", fps)

