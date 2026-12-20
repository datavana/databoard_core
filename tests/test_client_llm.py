import databoard_core.clients.client_llm as client_llm


class _FakeOpenAI:
    """Records the credentials each OpenAI client is created with."""
    instances = []

    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url
        _FakeOpenAI.instances.append(self)


# A client is reused while the server is unchanged, so the model is not reloaded per request.
def test_client_is_reused_when_server_is_unchanged(monkeypatch):
    _FakeOpenAI.instances.clear()
    monkeypatch.setattr(client_llm, 'OpenAI', _FakeOpenAI)

    client = client_llm.LlmClient()
    client.setServer('https://a', 'token-a')
    first = client.getClient()

    assert client.getClient() is first

    client.setServer('https://a', 'token-a')
    assert client.getClient() is first
    assert len(_FakeOpenAI.instances) == 1


# A new token invalidates the cached client, so the next answer uses the new credentials.
def test_client_is_invalidated_when_token_changes(monkeypatch):
    _FakeOpenAI.instances.clear()
    monkeypatch.setattr(client_llm, 'OpenAI', _FakeOpenAI)

    client = client_llm.LlmClient()
    client.setServer('https://a', 'token-a')
    first = client.getClient()

    client.setServer('https://a', 'token-b')
    second = client.getClient()

    assert second is not first
    assert second.api_key == 'token-b'
    assert len(_FakeOpenAI.instances) == 2


# A new URL invalidates the cached client as well.
def test_client_is_invalidated_when_url_changes(monkeypatch):
    _FakeOpenAI.instances.clear()
    monkeypatch.setattr(client_llm, 'OpenAI', _FakeOpenAI)

    client = client_llm.LlmClient()
    client.setServer('https://a', 'token-a')
    first = client.getClient()

    client.setServer('https://b', 'token-a')
    second = client.getClient()

    assert second is not first
    assert second.base_url == 'https://b'
    assert len(_FakeOpenAI.instances) == 2
