# Models

This folder holds the model files used by the image detection client
(`ImageClient`), for example YOLO weights. The files are not part of the
repository.

## Where to put a model

Place a model file here, named after the model:

```
resources/models/<model>.pt
```

The default model is `lucia`, so the line-detection model is placed at:

```
resources/models/lucia.pt
```

The model name used in the `detect` task and in the `ImageClient` is the file
name without the `.pt` extension, e.g. `lucia`.

## On the server

On the server, the model is usually mounted from outside the container (for
example a Docker volume or a mounted host folder). Point the
`DATABOARD_MODEL_FOLDER` environment variable to that folder:

```
DATABOARD_MODEL_FOLDER=/app/data/models
```

The folder must be shared by every worker, because each worker loads the model
itself.

## Downloading a model

Copy a trained YOLO model (`.pt` file) into this folder. For the DIO
line-detection model, follow the training instructions in the project
documentation and copy the resulting `.pt` file here.

## Dependencies

Image detection needs the `ultralytics` package:

```
pip install ultralytics
```

It is an optional dependency and is only imported when the image client is
used.
