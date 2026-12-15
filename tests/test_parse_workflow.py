import csv

import pytest

from databoard_core.clients import Client, ParserClient
from databoard_core.flows import BaseWorkflow, ParseWorkflow


def test_parser_client_inherits_client_initialization():
    client = ParserClient()

    assert isinstance(client, Client)
    assert client.settings == {}
    assert client.client is None


def test_parse_workflow_uses_base_workflow():
    assert isinstance(ParseWorkflow(), BaseWorkflow)


class StubParserClient(ParserClient):
    """Placeholder parser: answers with fixed XML derived from the input."""
    def answer(self, content):
        return {'text': f'<stub>{content}</stub>', 'status': None}


class LevelStubParserClient(ParserClient):
    """Placeholder parser: the input names the error level to report, or 'ok' for none."""
    def answer(self, content):
        failing = content in ('error', 'fatal')
        status = f'{content}: msg' if failing else None
        return {'text': f'<partial>{content}</partial>', 'status': status}


@pytest.fixture
def levelOptions():
    return {'model': 'levels', 'client': LevelStubParserClient}


@pytest.fixture
def stubOptions():
    return {'model': 'stub', 'client': StubParserClient}


# Every result has exactly the keys db_result and db_status, because the server and clients rely on this shape.
def test_returns_result_with_db_result_and_db_status_per_input(stubOptions):
    results = ParseWorkflow().dataToData(['a', 'b'], stubOptions)

    assert len(results) == 2
    for result in results:
        assert set(result.keys()) == {'db_result', 'db_status'}


# Results come back in input order, because clients match results to inputs by position and have no other identifier.
def test_preserves_input_order(stubOptions):
    results = ParseWorkflow().dataToData(['first', 'second', 'third'], stubOptions)

    assert [r['db_result'] for r in results] == [
        '<stub>first</stub>', '<stub>second</stub>', '<stub>third</stub>'
    ]


# An empty input list gives an empty result list instead of an error, so an empty batch is harmless.
def test_empty_list_returns_empty_list(stubOptions):
    assert ParseWorkflow().dataToData([], stubOptions) == []


# A single string behaves like a list of one, so callers need no special case and always get a list back.
def test_single_string_is_treated_as_list_of_one(stubOptions):
    results = ParseWorkflow().dataToData('only', stubOptions)

    assert results == [{'db_result': '<stub>only</stub>', 'db_status': None}]


# Default settings given to the constructor apply to later calls, so a workflow can be configured once and reused.
def test_settings_from_constructor_are_used(stubOptions):
    results = ParseWorkflow(stubOptions).dataToData(['x'])

    assert results[0]['db_result'] == '<stub>x</stub>'


def test_process_data_writes_results_when_output_is_requested(tmp_path, stubOptions):
    output = tmp_path / 'parsed.csv'

    results = ParseWorkflow().processData(['x'], str(output), stubOptions)

    with output.open(newline='') as file:
        row = next(csv.DictReader(file))
    assert results[0]['db_result'] == row['db_result'] == '<stub>x</stub>'
    assert row['db_status'] == ''


# The real DIO model keeps the result shape without crashing; its output quality is deliberately not tested here.
def test_dio_model_returns_result_shape():
    # Interface only: the output quality of the DIO parser is not tested here
    results = ParseWorkflow().dataToData(['anno domini'], {'model': 'dio'})

    assert len(results) == 1
    assert set(results[0].keys()) == {'db_result', 'db_status'}


# A model resolves deterministically to a transform module named after it.
def test_model_resolves_to_transform_module():
    assert ParserClient.moduleFor('dio') == 'databoard_core.resources.parser.dio.transform'


# Notices and warnings do not fail an input, so harmless remarks do not turn a clean batch into MIXED.
def test_notices_and_warnings_do_not_fail_the_input(levelOptions):
    results = ParseWorkflow().dataToData(['ok', 'notice', 'warning'], levelOptions)

    assert [r['db_status'] is None for r in results] == [True, True, True]


# Error and fatal entries fail an input, so callers can find the inscriptions that did not parse.
def test_error_and_fatal_fail_the_input(levelOptions):
    results = ParseWorkflow().dataToData(['error', 'fatal'], levelOptions)

    assert [r['db_status'] is not None for r in results] == [True, True]


# The failing level and message reach the status, so users can locate the problem in their text.
def test_status_carries_the_failing_level_and_message(levelOptions):
    result = ParseWorkflow().dataToData(['error'], levelOptions)[0]

    assert 'error' in result['db_status']
    assert 'msg' in result['db_status']


# A partial XML tree is returned together with the status, so users can see how far parsing got.
def test_partial_xml_is_kept_when_errors_occur(levelOptions):
    result = ParseWorkflow().dataToData(['error'], levelOptions)[0]

    assert result['db_status'] is not None
    assert result['db_result'] == '<partial>error</partial>'


# Each input gets its own status in a mixed batch, so one bad inscription does not hide the good ones.
def test_mixed_batch_has_a_status_per_input(levelOptions):
    results = ParseWorkflow().dataToData(['ok', 'error', 'warning', 'fatal'], levelOptions)

    assert [r['db_status'] is not None for r in results] == [False, True, False, True]


# A missing model is rejected with a message naming the field, so a client notices the mistake instead of getting wrong results.
def test_missing_model_is_rejected():
    with pytest.raises(ValueError, match="model"):
        ParseWorkflow().dataToData(['a'], {})


# A non-string model is rejected instead of crashing the workflow.
@pytest.mark.parametrize('model', [[], 1, ['dio']])
def test_non_string_model_is_rejected(model):
    with pytest.raises(ValueError, match='model.*string'):
        ParseWorkflow().dataToData(['a'], {'model': model})


# An invalid model name is rejected, so a model can never select an arbitrary module.
def test_invalid_model_name_is_rejected():
    with pytest.raises(ValueError, match='model'):
        ParseWorkflow().dataToData(['a'], {'model': 'not-a-valid-identifier'})


# The parser list can be asked whether a model is available, so the server can reject a request at submission.
def test_parser_availability_can_be_queried():
    assert ParserClient.hasModel('dio') is True
    assert ParserClient.hasModel('unknown') is False


def test_settings_configure_workflow_and_can_be_overridden(stubOptions, levelOptions):
    wf = ParseWorkflow(stubOptions)

    assert wf.dataToData('a')[0]['db_result'] == '<stub>a</stub>'
    assert wf.dataToData('warning', levelOptions)[0]['db_result'] == '<partial>warning</partial>'
    assert wf.dataToData('a')[0]['db_result'] == '<stub>a</stub>'


def test_model_is_passed_to_the_parser_client():
    class RecordingParserClient(StubParserClient):
        received = []

        def answer(self, content):
            RecordingParserClient.received.append(self.settings.get('model'))
            return super().answer(content)

    ParseWorkflow().dataToData(['a'], {'model': 'stub', 'client': RecordingParserClient})

    assert RecordingParserClient.received == ['stub']


# A valid model works, so the checks do not block correct requests.
def test_valid_model_works(stubOptions):
    assert ParseWorkflow().dataToData(['a'], stubOptions)[0]['db_result'] == '<stub>a</stub>'


# A single-line text is parsed as source text and never taken for a file name, so inputs cannot make the parser load files.
def test_dio_never_takes_a_single_line_text_for_a_file_name(tmp_path):
    secret = tmp_path / 'secret.txt'
    secret.write_text('SECRET-CONTENT')

    results = ParseWorkflow().dataToData(['anno domini', str(secret)], {'model': 'dio'})

    for result in results:
        assert 'File not found' not in str(result['db_status'])
        assert 'SECRET-CONTENT' not in str(result)
