import pandas as pd

from databoard_core import utils
import databoard_core.clients as clients
from .flows import BaseWorkflow


class ImageWorkflow(BaseWorkflow):
    """
    Workflow to run image detection with a model such as YOLO.

    Getting started:

    wf = ImageWorkflow()
    results = wf.dataToData(['image1.jpg', 'image2.jpg'])
    """

    def __init__(self, settings={}):
        """
        Init workflow class

        Settings:
        - model: The model name
        - client: Optional image client class or instance; overrides the default ImageClient.

        :param settings: Default settings
        :param model: Default model; overrides model in settings
        """
        super().__init__(settings)

    @staticmethod
    def getModel(settings):
        """Validate and extract the model from the settings."""

        defaultModel = 'lucia'
        model = settings.get('model', defaultModel)
        if model is None:
            raise ValueError("No model selected.")
        if not isinstance(model, str):
            raise ValueError("Option 'model' must be a string")

        if model == '':
            model = defaultModel

        return model

    @staticmethod
    def hasModel(model=None):
        """Check whether a model file is available."""
        return clients.ImageClient.hasModel(model)

    def getClient(self, settings):
        """
        Resolve the image client for a model.

        The 'client' setting overrides the default ImageClient, so tests and
        custom detectors can inject their own client.
        """
        model = self.getModel(settings)
        client = settings.get('client')
        if client is None:
            client = clients.ImageClient(model=model)
        elif isinstance(client, type):
            client = client()
            client.settings['model'] = model
        else:
            client.settings['model'] = model
        return client


    def processData(self, input, output=None, settings={}):
        """
        Detect shapes in the images.

        :param input: A data frame with a 'text' column holding image paths,
                      a string, or a list of image paths.
        :param output: Optional path to write the results as a table
        :param settings: See __init__(), overrides the default settings
        :raises ValueError: If the model is missing or invalid
        :return: A list with one result per image in input order.
                 Each result is a dict with the keys 'db_result' and 'db_status',
                 analogous to the LLM result. 'db_result' holds a JSON string of
                 the detected shapes, 'db_status' the status (None if none).
        """
        settings = {**self.settings, **settings}

        if isinstance(input, pd.DataFrame):
            if 'text' not in input.columns:
                raise ValueError("Input data frame must contain a 'text' column")
            images = input['text'].tolist()
        elif isinstance(input, str):
            images = [input]
        elif isinstance(input, list):
            images = input
        else:
            raise ValueError("Unsupported input format")

        client = self.getClient(settings)
        results = []
        for image in images:
            answer = client.answer(image)
            results.append({'db_result': answer.get('text'), 'db_status': answer.get('status')})

        if output is not None:
            utils.write_table(pd.DataFrame(results), output)

        return results

