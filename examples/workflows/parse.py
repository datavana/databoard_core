#%% Parse a list of texts
#
# Parse texts that are written in a Dialect, for example inscriptions
# in the DIO notation, and get XML.
#
# The model selects the parser, see the README.
# Note: Parsing happens locally. No LLM and no access token is needed.
#
# A DIO text is a complete inscription with container tags (sco, sec, par, lno),
# as it comes from the T3 database. The inscriptions below are invented.

from databoard_core.flows import ParseWorkflow

texts = [
    # The word separators are look-alike characters (U+2219), preprocessing replaces them by middle dots
    "<sco><sec><par><lno>Anno ∙ d(omi)ni ∙ M<sup>o</sup> ∙ cccc<sup>o</sup> ∙ lv ∙ [obiit]</lno></par></sec></sco>",
    # U+0387 is not covered by the preprocessing rules: the result is a parse error and a partial tree
    "<sco><sec><par><lno>Anno · d(omi)ni</lno></par></sec></sco>",
]

wf = ParseWorkflow(model='dio')

results = wf.dataToData(texts)

#%% There is one result per text, in the order of the input

for text, result in zip(texts, results):
    print(text)
    print("  db_status:", result['db_status'])
    print("  db_result:", result['db_result'])

#%% A model without a parser is rejected

try:
    wf.dataToData(texts, {'model': 'isodate'})
except ValueError as e:
    print(e)
