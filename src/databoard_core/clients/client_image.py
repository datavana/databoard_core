import json
import os
from pathlib import Path

from databoard_core.clients.client import Client


# Models live outside the repository, see the README. The folder can be
# overridden with the DATABOARD_MODEL_FOLDER environment variable.
_DEFAULT_MODEL_FOLDER = Path(__file__).parent.parent / 'resources' / 'models'

# The model used when none is given.
DEFAULT_MODEL = 'lucia'


def _modelFolder():
    """The folder that holds the model files."""
    return os.getenv('DATABOARD_MODEL_FOLDER', str(_DEFAULT_MODEL_FOLDER))


class ImageClient(Client):
    """
    A client that processes images with a detection model, for example YOLO.

    The 'model' setting selects the model file, which is loaded from the model
    folder. Like a model in the LLM client, it is a single name that resolves
    to a model file, e.g. 'lucia' -> 'lucia.pt'. The default model is 'lucia'.
    """
    def __init__(self, model=None, modelFolder=None):
        super().__init__()
        self.settings['model'] = model or DEFAULT_MODEL
        self.settings['modelFolder'] = modelFolder or _modelFolder()

    def modelPath(self):
        """
        The path of the model file.

        :return: The path of the model file
        """
        model = self.settings.get('model') or DEFAULT_MODEL
        return Path(self.settings['modelFolder']) / f'{model}.pt'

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
        return (Path(folder) / f'{model}.pt').is_file()

    def getClient(self):
        if self.client is None:
            from ultralytics import YOLO  # imported lazily: optional dependency
            self.client = YOLO(str(self.modelPath()))
        return self.client

    def answer(self, prompt):
        """
        Run detection on an image.

        :param prompt: A path to an image file.
        :return: A dict with the response text and status, see Client.answer().
                 The text is a JSON string of the detected shapes, each shape a
                 dict with the keys 'bbox', 'score', 'label' and 'polygon'.
        """
        try:
            model = self.getClient()
            predict = {'source': str(prompt), 'save': False, 'verbose': False}
            if self.settings.get('conf') is not None:
                predict['conf'] = self.settings['conf']
            if self.settings.get('imgsz') is not None:
                predict['imgsz'] = self.settings['imgsz']
            results = model.predict(**predict)
            shapes = self._shapes(results[0]) if results else []
            return {'text': json.dumps(shapes), 'status': None}
        except Exception as e:
            return {'text': None, 'status': str(e)}

    @staticmethod
    def _shapes(result):
        """
        Extract the detected shapes of one image from a YOLO result.

        A shape is a bounding box together with its score, label and, if the
        model segments, the polygon of its mask.

        :param result: A YOLO result
        :return: A list of dicts with the keys 'bbox', 'score', 'label' and 'polygon'
        """
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.xy if result.masks is not None else [None] * len(boxes)

        detections = []
        for box, conf, cls_id, mask in zip(xyxy, confs, cls_ids, masks):
            detections.append({
                'bbox': [float(v) for v in box],
                'score': float(conf),
                'label': result.names[int(cls_id)],
                'polygon': mask.tolist() if mask is not None else None,
            })
        return detections
