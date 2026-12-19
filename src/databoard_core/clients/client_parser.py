from importlib import import_module, util
from pathlib import Path

from databoard_core.clients.client import Client

class ParserClient(Client):
    """
    A parser client turns a text written in one dialect into XML.

    The 'model' setting selects the grammar, for example 'dio'.
    """
    def __init__(self, model=None):
        super().__init__()
        if model is not None:
            self.settings['model'] = model

    @staticmethod
    def moduleFor(model):
        """
        The transform module of a parser model.

        :param model: The parser model, for example 'dio'
        :return: The module name
        :raises ValueError: If the model is not a valid module identifier
        """
        if not isinstance(model, str) or not model.isidentifier():
            raise ValueError(f"Invalid parser model '{model}'")

        # A parser model selects the transform module, which is named after the model:
        # model 'dio' -> databoard_core.resources.parser.dio.transform
        modulePattern = 'databoard_core.resources.parser.{model}.transform'
        return modulePattern.format(model=model)

    @staticmethod
    def hasModel(model):
        """
        Check whether a model is available.

        :param model: The model, for example 'dio'
        :return: True or False
        """
        try:
            module_name = ParserClient.moduleFor(model)
        except ValueError:
            return False
        try:
            return util.find_spec(module_name) is not None
        except ImportError:
            return False

    @staticmethod
    def getModels():
        """
        List the available parser models (dialects).

        A model is a folder in the parser resources that provides a
        ``transform`` module, for example ``dio``.

        :return: A sorted list of model names
        """
        parserFolder = Path(__file__).parent.parent / 'resources' / 'parser'
        if not parserFolder.is_dir():
            return []
        return sorted(
            entry.name for entry in parserFolder.iterdir()
            if entry.is_dir() and (entry / 'transform.py').is_file()
        )

    def getClient(self):
        if self.client is None:
            module = import_module(self.moduleFor(self.settings.get('model')))
            self.client = module.Transform()
        return self.client

    @staticmethod
    def makeError(level, code, line, column, message):
        """
        Create an error entry

        :param level: One of 'notice', 'warning', 'error', 'fatal'
        :param code: The error code of the parser
        :param line: The line number or None
        :param column: The column number or None
        :param message: The error message
        :return: A dict
        """
        return {'level': level, 'code': code, 'line': line, 'column': column, 'message': message}

    def answer(self, content):
        """
        Parse a text

        :param content: The text to parse
        :return: A dict with the response text and status, see Client.answer().
                 The text is the XML (None if parsing produced no tree), the
                 status a summary of the failing errors (None if none).
        """
        try:
            xml, messages = self.getClient().transform(content)
            status = self._formatStatus(messages)
        except Exception as e:
            xml = None
            status = str(e)

        return {'text': xml, 'status': status}

    def _formatStatus(self, messages):
        """
        Format the failing parser messages into a single status string.

        :param messages: A list of DHParser messages
        :return: A status string, or None if no error or fatal occurred
        """
        errors = [self.convertError(message) for message in messages]
        failing = [e for e in errors if e.get('level') in ('error', 'fatal')]
        if not failing:
            return None

        parts = []
        for e in failing:
            if e.get('line') is not None:
                parts.append(f"{e['level']} at line {e['line']}, column {e['column']}: {e['message']}")
            else:
                parts.append(f"{e['level']}: {e['message']}")
        return '; '.join(parts)

    def convertError(self, message):
        """
        Convert a DHParser error to an error entry

        :param message: A DHParser Error object
        :return: A dict, see ParserClient.makeError()
        """
        from DHParser.error import WARNING, ERROR, FATAL

        if message.code >= FATAL:
            level = 'fatal'
        elif message.code >= ERROR:
            level = 'error'
        elif message.code >= WARNING:
            level = 'warning'
        else:
            level = 'notice'

        line = message.line if message.line >= 0 else None
        column = message.column if message.column >= 0 else None
        return self.makeError(level, message.code, line, column, str(message.message))
