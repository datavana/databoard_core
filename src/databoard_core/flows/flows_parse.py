import pandas as pd

from databoard_core import utils
import databoard_core.clients as clients
from .flows import BaseWorkflow


class ParseWorkflow(BaseWorkflow):
    """
    Workflow to parse texts written in a dialect and get XML.

    In contrast to the LLM workflows, no prompts or cache apply; the model
    selects the parser instead of an LLM.

    Getting started:

    wf = ParseWorkflow()
    results = wf.dataToData(['text one', 'text two'], {'model': 'dio'})
    """

    def __init__(self, settings={}, *, model=None):
        """
        Init workflow class

        Settings:
        - model: The parser model (dialect), for example 'dio'.
        - client: Optional parser client class or instance; overrides the
                  default ParserClient.

        :param settings: Default settings
        :param model: Default parser model; overrides model in settings
        """
        if model is not None:
            settings = {**settings, 'model': model}
        super().__init__(settings)

    @staticmethod
    def parserSettings(settings):
        """
        Validate and extract the parser model from the settings.
        """
        model = settings.get('model')
        if model is None:
            raise ValueError("Missing option 'model'")
        if not isinstance(model, str):
            raise ValueError("Option 'model' must be a string")
        if not model.isidentifier():
            raise ValueError(f"Invalid parser model '{model}'")
        return model

    @staticmethod
    def hasModel(model):
        """
        Check whether a parser model is available.
        """
        return clients.ParserClient.hasModel(model)

    def processData(self, input, output=None, settings={}):
        """
        Parse the text values in a data frame, string, or list of strings.

        :param input: A data frame with a 'text' column, a string, or a list of strings
        :param output: Optional path to write the parse results as a table
        :param settings: See __init__(), overrides the default settings
        :raises ValueError: If the model is missing or invalid
        :return: A list with one result per input in input order.
                 Each result is a dict with the keys 'db_result' and 'db_status',
                 analogous to the LLM result. 'db_result' holds the XML,
                 'db_status' a summary of the failing errors (None if none).
                 The XML may be a partial tree if errors occurred.
        """
        settings = {**self.settings, **settings}
        model = self.parserSettings(settings)

        if isinstance(input, pd.DataFrame):
            if 'text' not in input.columns:
                raise ValueError("Input data frame must contain a 'text' column")
            texts = input['text'].tolist()
        elif isinstance(input, str):
            texts = [input]
        elif isinstance(input, list):
            texts = input
        else:
            raise ValueError("Unsupported input format")

        client = self._parserClient(settings, model)
        results = [self.buildResult(client.answer(text)) for text in texts]

        if output is not None:
            utils.write_table(pd.DataFrame(results), output)

        return results

    def _parserClient(self, settings, model):
        """
        Resolve the parser client for a model.

        The 'client' setting overrides the default ParserClient, so tests and
        custom parsers can inject their own client.
        """
        client = settings.get('client')
        if client is None:
            client = clients.ParserClient(model=model)
        elif isinstance(client, type):
            client = client()
            client.settings['model'] = model
        else:
            client.settings['model'] = model
        return client

    def buildResult(self, answer):
        """
        Map the answer of a parser client to the common result shape.

        :param answer: A dict with the keys 'text' and 'status', see Client.answer()
        :return: A dict with the keys 'db_result' and 'db_status', analogous to
                 the LLM result. 'db_result' holds the XML, 'db_status' the status.
        """
        return {'db_result': answer.get('text'), 'db_status': answer.get('status')}
