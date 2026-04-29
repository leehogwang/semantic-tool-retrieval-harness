import importlib
import inspect
import math
from pathlib import Path

import pytest


def import_module(name):
    try:
        return importlib.import_module(f"src.{name}")
    except ModuleNotFoundError as exc:
        if exc.name in {f"src.{name}", "src"}:
            pytest.fail(f"Expected module src.{name} to be importable")
        raise


def first_callable(module, names):
    for name in names:
        candidate = getattr(module, name, None)
        if callable(candidate):
            return candidate
    available = sorted(
        name for name, value in vars(module).items() if not name.startswith("_") and callable(value)
    )
    pytest.fail(
        f"{module.__name__} should expose one of {names}; available public callables: {available}"
    )


def call_with_supported_kwargs(func, **kwargs):
    signature = inspect.signature(func)
    supported = {
        key: value
        for key, value in kwargs.items()
        if key in signature.parameters
        or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())
    }
    return func(**supported)


def as_result_texts(results):
    texts = []
    for item in results:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            texts.append(
                item.get("text")
                or item.get("content")
                or item.get("document")
                or item.get("description")
                or item.get("name")
                or ""
            )
        else:
            texts.append(
                getattr(item, "text", None)
                or getattr(item, "content", None)
                or getattr(item, "document", None)
                or getattr(item, "description", None)
                or getattr(item, "name", None)
                or str(item)
            )
    return texts


def test_manual_cosine_matches_numpy_and_sklearn_if_available():
    cosine = import_module("cosine")
    cosine_fn = first_callable(
        cosine,
        [
            "cosine_similarity_manual",
            "manual_cosine_similarity",
            "cosine_similarity",
            "cosine",
            "compute_cosine_similarity",
        ],
    )

    vector_a = [1.0, 2.0, 3.0]
    vector_b = [4.0, 5.0, 6.0]
    expected_numpy = sum(a * b for a, b in zip(vector_a, vector_b)) / (
        math.sqrt(sum(a * a for a in vector_a)) * math.sqrt(sum(b * b for b in vector_b))
    )

    actual = cosine_fn(vector_a, vector_b)
    assert actual == pytest.approx(expected_numpy, rel=1e-9, abs=1e-12)

    sklearn = pytest.importorskip("sklearn.metrics.pairwise")
    sklearn_expected = sklearn.cosine_similarity([vector_a], [vector_b])[0][0]
    assert actual == pytest.approx(sklearn_expected, rel=1e-9, abs=1e-12)


def test_cosine_handles_orthogonal_and_identical_vectors():
    cosine = import_module("cosine")
    cosine_fn = first_callable(
        cosine,
        [
            "cosine_similarity_manual",
            "manual_cosine_similarity",
            "cosine_similarity",
            "cosine",
            "compute_cosine_similarity",
        ],
    )

    assert cosine_fn([1, 0, 0], [0, 1, 0]) == pytest.approx(0.0)
    assert cosine_fn([2, -1, 3], [2, -1, 3]) == pytest.approx(1.0)


def test_keyword_search_returns_relevant_top_k_results():
    keyword_search = import_module("keyword_search")
    documents = [
        {"id": "weather", "text": "Fetch current weather and forecast for a city."},
        {"id": "calendar", "text": "Create calendar events and list meetings."},
        {"id": "mail", "text": "Search email inbox messages."},
    ]
    query = "weather forecast"

    search_class = getattr(keyword_search, "KeywordSearch", None)
    if inspect.isclass(search_class):
        instance = search_class(documents)
        search_fn = first_callable(instance, ["search", "query", "retrieve"])
        results = call_with_supported_kwargs(search_fn, query=query, text=query, top_k=2, k=2)
    else:
        search_fn = first_callable(
            keyword_search,
            ["keyword_search", "search", "search_keywords", "rank_by_keywords"],
        )
        try:
            results = call_with_supported_kwargs(
                search_fn, query=query, text=query, documents=documents, docs=documents, top_k=2, k=2
            )
        except TypeError:
            results = search_fn(query, documents, top_k=2)

    assert len(results) == 2
    texts = as_result_texts(results)
    assert "weather" in texts[0].lower()
    assert all("weather" in text.lower() or "forecast" in text.lower() for text in texts[:1])


def test_token_counter_shows_enriched_text_costs_more_tokens_than_reduced_text():
    token_counter = import_module("token_counter")
    count_tokens = first_callable(token_counter, ["count_tokens", "token_count", "num_tokens"])

    verbose_text = (
        "Tool name: weather lookup. Description: fetch current weather, hourly forecast, "
        "temperature, humidity, wind speed, and alerts for a requested city."
    )
    reduced_text = "weather lookup current forecast city"

    verbose_count = count_tokens(verbose_text)
    reduced_count = count_tokens(reduced_text)

    assert isinstance(verbose_count, int)
    assert isinstance(reduced_count, int)
    assert verbose_count > reduced_count
    assert reduced_count > 0


def test_enriched_embedding_can_reduce_tool_text_before_embedding():
    enriched_embedding = import_module("enriched_embedding")
    reducer = first_callable(
        enriched_embedding,
        [
            "reduce_text",
            "reduce_tokens",
            "compress_tool_text",
            "build_reduced_text",
            "summarize_tool",
        ],
    )

    tool = {
        "name": "weather",
        "description": "Fetch current weather, forecast, and severe weather alerts for a location.",
        "parameters": {
            "location": "City and country or region",
            "units": "metric or imperial temperature units",
        },
    }
    verbose_text = " ".join([tool["name"], tool["description"], str(tool["parameters"])])
    reduced = call_with_supported_kwargs(reducer, tool=tool, item=tool, text=verbose_text)

    assert isinstance(reduced, str)
    assert "weather" in reduced.lower()
    assert len(reduced.split()) <= len(verbose_text.split())


def test_data_loader_loads_sample_tool_records():
    data_loader = import_module("data_loader")
    loader = first_callable(
        data_loader,
        ["load_sample_data", "load_samples", "load_tools", "load_data", "load_tool_data"],
    )

    sample_path = Path(__file__).with_name("sample_tools.json")
    data = call_with_supported_kwargs(loader, path=sample_path, file_path=sample_path)

    assert isinstance(data, list)
    assert len(data) >= 3
    assert all(isinstance(item, dict) for item in data)
    assert {item.get("name") for item in data} >= {"weather", "calendar", "email"}


class FakeEmbedder:
    def embed(self, text):
        text = text.lower()
        if "weather" in text or "forecast" in text:
            return [1.0, 0.0, 0.0]
        if "calendar" in text or "meeting" in text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def encode(self, text):
        return self.embed(text)

    def __call__(self, text):
        return self.embed(text)


def test_retriever_returns_semantically_closest_tool_with_fake_embeddings():
    retriever_module = import_module("retriever")
    retriever_class = getattr(retriever_module, "Retriever", None) or getattr(
        retriever_module, "SemanticRetriever", None
    )
    if not inspect.isclass(retriever_class):
        pytest.fail("src.retriever should expose Retriever or SemanticRetriever")

    tools = [
        {"name": "weather", "description": "Forecast and current weather by location."},
        {"name": "calendar", "description": "Schedule meetings and create calendar events."},
        {"name": "email", "description": "Search and summarize inbox messages."},
    ]

    try:
        retriever = retriever_class(tools=tools, embedder=FakeEmbedder())
    except TypeError:
        try:
            retriever = retriever_class(tools, FakeEmbedder())
        except TypeError:
            retriever = retriever_class(tools)
            if hasattr(retriever, "embedder"):
                retriever.embedder = FakeEmbedder()
            elif hasattr(retriever, "embedding_model"):
                retriever.embedding_model = FakeEmbedder()

    retrieve = first_callable(retriever, ["retrieve", "search", "query"])
    results = call_with_supported_kwargs(
        retrieve, query="I need tomorrow's weather forecast", text="I need tomorrow's weather forecast", top_k=1, k=1
    )

    assert len(results) >= 1
    assert "weather" in as_result_texts(results)[0].lower()
