import json
import os
from pathlib import Path

import numpy as np

from databoard_core.clients.client import Client


# Models live outside the repository, see the README. The folder can be
# overridden with the DATABOARD_MODEL_FOLDER environment variable.
_DEFAULT_MODEL_FOLDER = Path(__file__).parent.parent / 'resources' / 'models'

# The model used when none is given.
DEFAULT_MODEL = 'lucia'

# Class names of the default model, used for labeling. Override with the
# 'names' setting. The number of classes is read from the model itself.
DEFAULT_NAMES = ['line']


def _modelFolder():
    """The folder that holds the model files."""
    return os.getenv('DATABOARD_MODEL_FOLDER', str(_DEFAULT_MODEL_FOLDER))


class ImageClient(Client):
    """
    A client that runs image detection with a YOLO model via ONNX Runtime.

    Inference only: the model is exported to ONNX (e.g. 'lucia.onnx') and run
    with onnxruntime, without torch or ultralytics. The 'model' setting selects
    the model file, the 'names' setting the class names.

    The result is a JSON string of the detected shapes. Each shape is a dict
    with the keys 'bbox' (x1, y1, x2, y2), 'score', 'label' and 'polygon'
    (None if the model does not segment).
    """
    def __init__(self, model=None, modelFolder=None, names=None):
        super().__init__()
        self.settings['model'] = model or DEFAULT_MODEL
        self.settings['modelFolder'] = modelFolder or _modelFolder()
        self.settings['names'] = names or DEFAULT_NAMES

    def modelPath(self):
        """
        The path of the model file.

        :return: The path of the ONNX model file
        """
        model = self.settings.get('model') or DEFAULT_MODEL
        return Path(self.settings['modelFolder']) / f'{model}.onnx'

    @staticmethod
    def hasModel(model=None, modelFolder=None):
        """
        Check whether a model file is available.

        :param model: The model name, defaults to 'lucia'
        :param modelFolder: The model folder, defaults to DATABOARD_MODEL_FOLDER
        :return: True or False
        """
        model = model or DEFAULT_MODEL
        if not isinstance(model, str):
            return False
        folder = modelFolder or _modelFolder()
        return (Path(folder) / f'{model}.onnx').is_file()

    def getClient(self):
        if self.client is None:
            import onnxruntime as ort  # imported lazily: optional dependency
            self.client = ort.InferenceSession(str(self.modelPath()), providers=['CPUExecutionProvider'])
        return self.client

    def answer(self, prompt):
        """
        Run detection on an image.

        :param prompt: A path to an image file.
        :return: A dict with the response text and status, see Client.answer().
                 The text is a JSON string of the detected shapes.
        """
        try:
            session = self.getClient()
            input_info = session.get_inputs()[0]
            imgsz = input_info.shape[2]  # [batch, 3, height, width]
            blob, scale, pad, shape = self._preprocess(str(prompt), imgsz)
            outputs = session.run(None, {input_info.name: blob})
            shapes = self._postprocess(outputs, scale, pad, shape, imgsz)
            return {'text': json.dumps(shapes), 'status': None}
        except Exception as e:
            return {'text': None, 'status': str(e)}

    @staticmethod
    def _preprocess(path, imgsz):
        """
        Load an image, letterbox it to imgsz and prepare the network input.

        :return: A tuple with the input blob [1, 3, imgsz, imgsz], the scale,
                 the padding (dw, dh) and the original shape (h, w).
        """
        import cv2
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Cannot read image '{path}'")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        scale = min(imgsz / h, imgsz / w)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        dw, dh = (imgsz - new_w) / 2, (imgsz - new_h) / 2

        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[None]
        return blob, scale, (dw, dh), (h, w)

    def _postprocess(self, outputs, scale, pad, shape, imgsz):
        """
        Decode the network output into shapes.

        The model follows the ultralytics ONNX export: the first output holds
        [cx, cy, w, h, class scores, (mask coefficients)] per anchor. A second
        output (mask prototypes) is present for segmentation models.
        """
        preds = np.squeeze(outputs[0], axis=0)  # [channels, anchors]
        preds = preds.transpose(1, 0)  # [anchors, channels]

        has_masks = len(outputs) > 1
        n_classes = preds.shape[1] - 4 - (32 if has_masks else 0)

        boxes = preds[:, :4]  # cx, cy, w, h in pixels
        scores = preds[:, 4:4 + n_classes]
        mask_coeffs = preds[:, 4 + n_classes:] if has_masks else None

        class_ids = scores.argmax(axis=1)
        confs = scores.max(axis=1)

        conf = self.settings.get('conf', 0.25)
        keep = confs > conf
        boxes, confs, class_ids = boxes[keep], confs[keep], class_ids[keep]
        if mask_coeffs is not None:
            mask_coeffs = mask_coeffs[keep]

        if len(boxes) == 0:
            return []

        # cxcywh -> xyxy
        xyxy = np.stack([
            boxes[:, 0] - boxes[:, 2] / 2,
            boxes[:, 1] - boxes[:, 3] / 2,
            boxes[:, 0] + boxes[:, 2] / 2,
            boxes[:, 1] + boxes[:, 3] / 2,
        ], axis=1)

        # Undo the letterbox and clip to the image.
        dw, dh = pad
        h, w = shape
        xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - dw) / scale, 0, w)
        xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - dh) / scale, 0, h)

        keep = self._nms(xyxy, confs, self.settings.get('iou', 0.45))
        xyxy, confs, class_ids = xyxy[keep], confs[keep], class_ids[keep]
        if mask_coeffs is not None:
            mask_coeffs = mask_coeffs[keep]

        if has_masks:
            polygons = self._polygons(outputs[1], mask_coeffs, scale, pad, shape, imgsz)
        else:
            polygons = [None] * len(confs)

        names = self.settings['names'] or []
        detections = []
        for box, score, cls_id, polygon in zip(xyxy, confs, class_ids, polygons):
            cls_id = int(cls_id)
            detections.append({
                'bbox': [round(float(v), 1) for v in box],
                'score': round(float(score), 4),
                'label': names[cls_id] if cls_id < len(names) else f'class_{cls_id}',
                'polygon': polygon,
            })
        return detections

    @staticmethod
    def _nms(boxes, scores, iou_threshold):
        """Non-maximum suppression, returning the indices to keep."""
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
            order = order[np.where(iou <= iou_threshold)[0] + 1]
        return np.array(keep, dtype=int)

    @staticmethod
    def _polygons(prototypes, mask_coeffs, scale, pad, shape, imgsz):
        """
        Decode the segmentation masks and extract their polygons.

        :return: A list with one polygon (a list of [x, y] points) per detection.
        """
        import cv2
        proto = np.squeeze(prototypes, axis=0)  # [32, mh, mw]
        mh, mw = proto.shape[1:]

        masks = mask_coeffs @ proto.reshape(proto.shape[0], -1)  # [M, mh*mw]
        masks = 1.0 / (1.0 + np.exp(-masks))  # sigmoid
        masks = masks.reshape(-1, mh, mw)

        dw, dh = pad
        h, w = shape
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        top, left = int(round(dh)), int(round(dw))

        polygons = []
        for mask in masks:
            mask = cv2.resize(mask, (imgsz, imgsz))
            cropped = mask[top:top + new_h, left:left + new_w]
            cropped = cv2.resize(cropped, (w, h))
            binary = (cropped > 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                contour = max(contours, key=cv2.contourArea)
                polygons.append(contour.reshape(-1, 2).astype(float).tolist())
            else:
                polygons.append(None)
        return polygons
