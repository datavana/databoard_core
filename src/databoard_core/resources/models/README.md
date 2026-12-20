# Models

This folder holds the ONNX model files used by the image detection client
(`ImageClient`). The files are not part of the repository.

## Where to put a model

Place an ONNX model file here, named after the model:

```
resources/models/<model>.onnx
```

The default model is `lucia`, so the line-detection model is placed at:

```
resources/models/lucia.onnx
```

The model name used in the `detect` task and in the `ImageClient` is the file
name without the `.onnx` extension, e.g. `lucia`.

## Exporting a model to ONNX

The model is used for inference only. Export a trained YOLO model with
ultralytics (or another tool) to ONNX, for example:

```
yolo export model=lucia.pt format=onnx
```

Then copy the resulting `lucia.onnx` file here. The model must be exported
with the input size and class count it will be used with; the client reads both
from the ONNX file itself.

## On the server

On the server, the model is usually mounted from outside the container (for
example a Docker volume or a mounted host folder). Point the
`DATABOARD_MODEL_FOLDER` environment variable to that folder:

```
DATABOARD_MODEL_FOLDER=/app/data/models
```

The folder must be shared by every worker, because each worker loads the model
itself.

## Dependencies

Image detection runs with ONNX Runtime, without torch or ultralytics:

```
pip install onnxruntime opencv-python-headless
```
