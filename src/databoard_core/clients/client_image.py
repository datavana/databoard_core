import json
import os
from pathlib import Path

import numpy as np

from databoard_core.clients.client import Client

class ImageClient(Client):
    """
    A client that runs image detection with a YOLO model via ONNX Runtime.

    Inference only: the model is exported to ONNX (e.g. 'lucia.onnx') and run
    with onnxruntime, without torch or ultralytics. The 'model' setting selects
    the model file, the 'names' setting the class names.

    The following settings tune the detection (see the /tasks/run endpoint):
    - conf: The confidence threshold for detections (default 0.25).
    - iou: The non-maximum-suppression IoU threshold (default 0.45).
    - maskconf: The confidence threshold for mask pixels, values below are cut
      off when the polygon is traced (default 0.7).
    - simplify: How much the polygon outline is simplified, as a fraction of
      its perimeter (default 0.005; 0 disables simplification).
    - rectify: How strongly to straighten the short ends of line polygons
      (default 0.5; 0 disables rectification).

    The result is a JSON string of the detected shapes. Each shape is a dict
    with the keys 'bbox' (x1, y1, x2, y2), 'score', 'label' and 'polygon'
    (None if the model does not segment).
    """

    # Cache the ONNX sessions per model path, so the model is loaded and
    # graph-optimized only once per worker process, not per image.
    _sessions = {}

    def __init__(self, model=None, names=None):
        super().__init__()

        defaultModel = 'lucia'
        defaultNames = ['line']

        self.settings['model'] = model or defaultModel
        self.settings['modelFolder'] = ImageClient.modelFolder()
        self.settings['names'] = names or defaultNames
        self.settings['conf'] = 0.25
        self.settings['iou'] = 0.45
        self.settings['maskconf'] = 0.7
        self.settings['simplify'] = 0.005
        self.settings['rectify'] = 0.5

    @staticmethod
    def modelFolder():
        """The folder that holds the model files."""
        folder = Path(__file__).parent.parent / 'resources' / 'models'
        env = os.getenv('DATABOARD_MODEL_FOLDER')
        return Path(env) if env else folder

    @staticmethod
    def hasModel(model=None):
        """
        Check whether a model file is available.

        :param model: The model name
        :return: True or False
        """
        if not isinstance(model, str):
            return False
        return (ImageClient.modelFolder() / f'{model}.onnx').is_file()

    @staticmethod
    def getModels():
        """
        List the available detection models.

        :return: A sorted list of model names (without the .onnx extension)
        """
        folder = ImageClient.modelFolder()
        if not folder.is_dir():
            return []
        return sorted(path.stem for path in folder.glob('*.onnx'))

    def modelPath(self):
        """
        The path of the model file.

        :return: The path of the ONNX model file
        """
        model = self.settings.get('model')
        return Path(self.settings['modelFolder']) / f'{model}.onnx'

    def getClient(self):
        path = str(self.modelPath())
        session = ImageClient._sessions.get(path)
        if session is None:
            import onnxruntime as ort  # imported lazily: optional dependency
            options = ort.SessionOptions()
            threads = os.getenv('DATABOARD_ONNX_THREADS')
            if threads:
                options.intra_op_num_threads = int(threads)
            session = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider'])
            ImageClient._sessions[path] = session
        return session

    def answer(self, prompt):
        """
        Run detection on an image.

        :param prompt: A path or URL to an image file.
        :return: A dict with the response text and status, see Client.answer().
                 The text is a JSON string of the detected shapes.
        """
        try:
            session = self.getClient()
            input_info = session.get_inputs()[0]
            imgsz = input_info.shape[2]  # [batch, 3, height, width]
            image = self._loadImage(str(prompt))
            blob, scale, pad, shape = self._letterbox(image, imgsz)
            outputs = session.run(None, {input_info.name: blob})
            shapes = self._postprocess(image, outputs, scale, pad, shape, imgsz)
            return {'text': json.dumps(shapes), 'status': None}
        except Exception as e:
            return {'text': None, 'status': str(e)}

    @staticmethod
    def _loadImage(path):
        """Load an image from a local path or URL and return it as RGB."""
        import cv2
        if path.startswith('http://') or path.startswith('https://'):
            from databoard_core.utils import download_url
            data = download_url(path)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        else:
            image = cv2.imread(path)

        if image is None:
            raise ValueError(f"Cannot read image '{path}'")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _letterbox(image, imgsz):
        """
        Letterbox an image to imgsz and prepare the network input.

        :return: A tuple with the input blob [1, 3, imgsz, imgsz], the scale,
                 the padding (dw, dh) and the original shape (h, w).
        """
        import cv2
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

    def _postprocess(self, image, outputs, scale, pad, shape, imgsz):
        """
        Run the post-processing pipeline over the raw model output.

        The pipeline consists of configurable steps (see _pipeline). Each step
        receives a context holding the image, the raw model output and the
        detections produced by earlier steps, so a step can feed the image
        and/or previous results into further processing (for example additional
        models).
        """
        context = {
            'image': image,
            'outputs': outputs,
            'scale': scale,
            'pad': pad,
            'shape': shape,
            'imgsz': imgsz,
            'detections': [],
        }
        for step in self._pipeline():
            step(context)
        return context['detections']

    def _pipeline(self):
        """The post-processing steps, in order (hardcoded for now)."""
        return [
            self._detect,
            self._rectifyLines,
        ]

    def _detect(self, context):
        """
        Step 1: decode the model output into detections (boxes and polygons).

        The model follows the ultralytics ONNX export: the first output holds
        [cx, cy, w, h, class scores, (mask coefficients)] per anchor. A second
        output (mask prototypes) is present for segmentation models.
        """
        outputs = context['outputs']
        scale = context['scale']
        pad = context['pad']
        shape = context['shape']
        imgsz = context['imgsz']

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
            context['detections'] = []
            return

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
            maskconf = self.settings.get('maskconf', 0.5)
            simplify = self.settings.get('simplify', 0.005)
            polygons = self._polygons(outputs[1], mask_coeffs, scale, pad, shape, imgsz, xyxy, maskconf, simplify)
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
        context['detections'] = detections

    def _rectifyLines(self, context):
        """Step 2: straighten the short ends of line polygons."""
        weight = self.settings.get('rectify', 1.0)
        if not weight:
            return
        for detection in context['detections']:
            polygon = detection.get('polygon')
            if polygon:
                detection['polygon'] = self._rectifyPolygon(polygon, weight)

    @staticmethod
    def _rectifyPolygon(polygon, weight):
        """
        Straighten the short ends of a band-shaped polygon.

        A line is a thin band with two long sides and two short ends. The band
        direction is found via the principal axis, so it follows the band even
        when it is rotated. The short ends are then pulled perpendicular to the
        band direction, so the corners become right angles. The result is
        blended with the original by `weight` (0 leaves the polygon unchanged,
        1 fully rectifies it). Points on the long sides keep their shape; only
        the ends are straightened.

        :param polygon: A list of [x, y] points.
        :param weight: How strongly to rectify (0 to 1).
        :return: The rectified polygon.
        """
        pts = np.array(polygon, dtype=float)
        n = len(pts)
        if n < 4 or weight <= 0:
            return polygon

        # Band direction: a rough estimate via PCA, then refined to the average
        # of the long sides, so the ends become orthogonal to the sides
        # themselves (correct for rotated bands and tilted ends).
        center = pts.mean(axis=0)
        cov = (pts - center).T @ (pts - center)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        if eigenvalues[-1] < 2.0 * eigenvalues[-2]:
            return polygon  # not an elongated band

        rough = eigenvectors[:, -1]
        rough = rough / np.linalg.norm(rough)
        perpendicular = np.array([-rough[1], rough[0]])

        edges = np.roll(pts, -1, axis=0) - pts
        is_long = np.abs(edges @ rough) > np.abs(edges @ perpendicular)

        direction = np.zeros(2)
        for i in range(n):
            if not is_long[i]:
                continue
            edge = edges[i]
            if edge @ rough < 0:
                edge = -edge
            direction += edge
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            return polygon
        direction = direction / norm

        along = pts @ direction
        target = along.copy()
        for i in range(n):
            if is_long[i]:
                continue
            j = (i + 1) % n
            mean = (along[i] + along[j]) / 2
            target[i] = mean
            target[j] = mean

        blended = along * (1 - weight) + target * weight
        rectified = pts + (blended - along)[:, None] * direction[None, :]
        return rectified.tolist()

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
    def _polygons(prototypes, mask_coeffs, scale, pad, shape, imgsz, boxes, maskconf=0.5, simplify=0.005):
        """
        Decode the segmentation masks and extract their polygons.

        The mask is decoded at the prototype resolution, upsampled to the
        original image and cropped to the detection bounding box, so the
        polygon stays within the box. The outline is then simplified, so it
        has a small number of points instead of a pixel-by-pixel trace.

        :param boxes: The detection boxes (x1, y1, x2, y2) in image coordinates.
        :param maskconf: The mask pixel threshold; pixels below it are excluded.
        :param simplify: The outline simplification factor, as a fraction of the
            contour perimeter (0 disables simplification).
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
        for mask, box in zip(masks, boxes):
            mask = cv2.resize(mask, (imgsz, imgsz))
            cropped = mask[top:top + new_h, left:left + new_w]
            cropped = cv2.resize(cropped, (w, h))
            binary = (cropped > maskconf).astype(np.uint8)

            # Restrict the mask to the detection box (with a small margin), so
            # scattered mask noise outside the box cannot enlarge the polygon.
            margin = 2
            x1 = max(0, int(round(box[0])) - margin)
            y1 = max(0, int(round(box[1])) - margin)
            x2 = min(w, int(round(box[2])) + margin)
            y2 = min(h, int(round(box[3])) + margin)
            roi = binary[y1:y2, x1:x2]

            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                polygons.append(None)
                continue

            contour = max(contours, key=cv2.contourArea)

            # Simplify the outline and shift the points back to image coordinates.
            epsilon = simplify * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            points = approx.reshape(-1, 2).astype(float)
            points[:, 0] += x1
            points[:, 1] += y1
            polygons.append(points.tolist())

        return polygons
