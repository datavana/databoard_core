#
# Transform DIO transcriptions into XML
#
# Step 1: Preprocess the text.
#         Replaces broken markup and look-alike characters, see preprocess.csv.
# Step 2: Parse the text with the dio.ebnf grammar, using the settings from dioConfig.ini.
# Step 3: Serialize the tree as slim XML: letters, spaces, terminators and binders
#         become plain text, lines are kept inline.
#
# This is the Databoard version of transform/parse.py in the grammar development project (leiden).
#

import csv
import re
import sys
from pathlib import Path

from DHParser.configuration import read_local_config

from databoard_core.resources.parser.dio import dioParser

class Transform:
    """
    Wrap a generated parser into a common interface.

    The transform preprocesses, parses and serializes a text. Every dialect
    provides a Transform class with the same interface, so the parser client
    can load them uniformly.
    """

    def __init__(self):
        self.stringTags = [
            "letters", "terminator", "space", "binder"
        ]

        self.inlineTags = [
            "lno", "lin", "snt", "snr", "wtr", "z", "abr", "del", "cpl", "add", "insec", "lig",
            "b", "strong", "em", "chr", "sup", "sub", "nl", "appalpha", "appnum", "bare_lno"
        ]

        # The settings must be in place before the first parse in a process or thread reads them
        # DHParser's read_local_config() inspects __main__.__file__, which is
        # absent when running via `python -c` (e.g. the fresh-process test) or
        # an embedded interpreter, so give it a value in that case.
        main = sys.modules.get('__main__')
        if main is not None and not hasattr(main, '__file__'):
            main.__file__ = ''

        path = self.getResourcesFolder() / 'dioConfig.ini'
        if not read_local_config(str(path)):
            raise FileNotFoundError(f"Missing parser configuration {path}")

    def transform(self, text):
        """
        Preprocess, parse and serialize a DIO transcription

        :param text: The raw text
        :return: A tuple with the XML (None if parsing produced no tree) and the list of DHParser messages
        """
        source = self.preprocess(text)

        # DHParser takes a text without a line break for a file name.
        # A line break makes sure the content is always parsed as source text, never loaded as a file.
        if '\n' not in source:
            source += '\n'

        tree, messages = dioParser.compile_snippet(source)

        if tree is not None:
            # The document wrapper is an implementation detail of the grammar;
            # unwrap it so the result is either the container (sco) or the bare
            # inscription, without the synthetic document element.
            if tree.name == 'doc' and len(tree.children) == 1:
                tree = tree.children[0]
            xml = tree.as_xml(string_tags=self.stringTags, inline_tags=self.inlineTags, indentation=2)
        else:
            xml = None

        return xml, messages

    def getResourcesFolder(self):
        """
        Get the path to the resources folder

        :return:
        """
        return Path(__file__).parent

    def loadRules(self, filename):
        """
        Load the preprocessing rules

        :param filename: A semicolon separated file with the columns search (a regex) and replace.
                         Further columns (cases, comment) are documentation only.
        :return: A list of tuples with the compiled pattern and the replacement
        """
        with open(filename, encoding='utf-8', newline='') as file:
            return [(re.compile(row['search']), row['replace']) for row in csv.DictReader(file, delimiter=';')]

    def preprocess(self, text):
        """
        Unify a raw transcription before parsing

        :param text: The raw text
        :return: The text with all rules applied in file order, without surrounding whitespace and BOM
        """
        rules = self.loadRules(self.getResourcesFolder() / 'preprocess.csv')

        for pattern, replace in rules:
            text = pattern.sub(replace, text)

        # Remove the BOM first, otherwise whitespace after it would be kept
        return text.lstrip('\ufeff').strip()