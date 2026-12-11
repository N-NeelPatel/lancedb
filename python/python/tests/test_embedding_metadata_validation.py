# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The LanceDB Authors

import json

import lance
import lancedb
import pyarrow as pa
import pytest
from lancedb.embeddings.base import TextEmbeddingFunction
from lancedb.embeddings.registry import (
    EmbeddingFunctionRegistry,
    get_registry,
    parse_embedding_functions_metadata,
)

_MALFORMED = "Invalid embedding_functions metadata"


class MetadataValidationEmbedding(TextEmbeddingFunction):
    def ndims(self):
        return 2

    def generate_embeddings(self, texts):
        return [[0.0, 0.0] for _ in texts]


def _table_with_metadata(meta_value: str | None, tmp_path):
    fields = [("text", pa.string()), ("vector", pa.list_(pa.float32(), 2))]
    metadata = None
    if meta_value is not None:
        metadata = {b"embedding_functions": meta_value.encode()}
    schema = pa.schema(fields, metadata=metadata)
    rows = pa.Table.from_pylist([{"text": "a", "vector": [0.0, 1.0]}], schema=schema)
    lance.write_dataset(rows, str(tmp_path / "t.lance"))
    return lancedb.connect(str(tmp_path)).open_table("t")


@pytest.mark.parametrize(
    "meta_value",
    [
        "null",
        "[{}]",
        "",
        "{}",
        '{"name": "x"}',
        "not json",
    ],
)
def test_malformed_embedding_metadata_parse_functions(meta_value):
    metadata = {b"embedding_functions": meta_value.encode()}
    with pytest.raises(ValueError, match=_MALFORMED):
        parse_embedding_functions_metadata(metadata)


@pytest.mark.parametrize(
    "meta_value",
    [
        "null",
        "[{}]",
        "",
        "{}",
    ],
)
def test_malformed_embedding_metadata_writes_fail(tmp_path, meta_value):
    table = _table_with_metadata(meta_value, tmp_path)
    assert table.count_rows() == 1
    assert table.search([0.0, 1.0]).limit(1).to_list()

    row = {"text": "b", "vector": [1.0, 0.0]}
    with pytest.raises(ValueError, match=_MALFORMED):
        table.add([row])

    with pytest.raises(ValueError, match=_MALFORMED):
        (
            table.merge_insert("text")
            .when_not_matched_insert_all()
            .execute([{"text": "c", "vector": [0.5, 0.5]}])
        )

    with pytest.raises(ValueError, match=_MALFORMED):
        table.update(values={"text": "updated"})


def test_unregistered_embedding_function_name(tmp_path):
    meta = json.dumps(
        [
            {
                "name": "my-custom-fn",
                "model": {},
                "source_column": "text",
                "vector_column": "vector",
            }
        ]
    )
    table = _table_with_metadata(meta, tmp_path)
    with pytest.raises(
        KeyError, match="my-custom-fn.*not registered in the current process"
    ):
        _ = table.embedding_functions


def test_unregistered_name_via_parse_functions():
    metadata = {
        b"embedding_functions": json.dumps(
            [
                {
                    "name": "missing-fn",
                    "model": {},
                    "source_column": "text",
                    "vector_column": "vector",
                }
            ]
        ).encode()
    }
    registry = EmbeddingFunctionRegistry()
    with pytest.raises(
        KeyError, match="missing-fn.*not registered in the current process"
    ):
        registry.parse_functions(metadata)


def test_valid_metadata_allows_add_with_vectors(tmp_path):
    registry = get_registry()
    alias = "metadata-validation-embedding"
    if alias not in registry.list_functions():
        registry.register(alias)(MetadataValidationEmbedding)
    meta = json.dumps(
        [
            {
                "name": alias,
                "model": {},
                "source_column": "text",
                "vector_column": "vector",
            }
        ]
    )
    table = _table_with_metadata(meta, tmp_path)
    assert isinstance(
        table.embedding_functions["vector"].function, MetadataValidationEmbedding
    )
    table.add([{"text": "b", "vector": [1.0, 0.0]}])
    assert table.count_rows() == 2
