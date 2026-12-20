from databoard_core.clients import ParserClient, ImageClient


# The parser client lists the dialects that provide a transform module, so the
# server can expose the available parsers.
def test_parser_client_lists_available_models():
    assert 'dio' in ParserClient.getModels()


# The image client lists the .onnx files in the model folder, without the
# extension, so the server can expose the available detection models.
def test_image_client_lists_onnx_models(tmp_path, monkeypatch):
    (tmp_path / 'lucia.onnx').touch()
    (tmp_path / 'other.onnx').touch()
    (tmp_path / 'ignored.pt').touch()

    monkeypatch.setenv('DATABOARD_MODEL_FOLDER', str(tmp_path))

    assert ImageClient.getModels() == ['lucia', 'other']


# An empty model folder gives an empty list instead of an error.
def test_image_client_empty_model_folder(tmp_path, monkeypatch):
    monkeypatch.setenv('DATABOARD_MODEL_FOLDER', str(tmp_path))

    assert ImageClient.getModels() == []
