"""
bedrock_llm.py
==============
AWS Bedrock wrappers for the GraphRAG pipeline.

  Extraction : Amazon Nova Pro  — Converse API + forced tool-use for
               structured JSON that maps directly to GraphExtraction.
  Q&A        : Amazon Nova Micro — Converse API plain-text completion.

Credentials are read from settings.json (via config.load_settings).
If access_key_id / secret_access_key are empty strings the standard
boto3 credential chain (env vars, ~/.aws, IAM role) is used instead.
"""
from __future__ import annotations

import time
from typing import Callable

import boto3
from botocore.exceptions import ClientError

from extract_triples import (
    Entity,
    EntityType,
    GraphExtraction,
    Relationship,
    SYSTEM_INSTRUCTIONS,
)

# ---------------------------------------------------------------------------
# JSON schema that mirrors the GraphExtraction Pydantic model.
# Passed to Nova Pro as the tool inputSchema so it always returns
# a valid structured payload.
# ---------------------------------------------------------------------------
_GRAPH_TOOL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "description": "Named entities extracted from the text.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Canonical proper name, no leading article.",
                    },
                    "type": {
                        "type": "string",
                        "enum": [
                            "Organization", "Committee", "Person", "Role",
                            "Policy", "Program", "Project", "FocusArea",
                            "Location", "BeneficiaryGroup", "Regulation",
                            "StatutoryProvision", "Fund",
                        ],
                        "description": "Entity type from the controlled vocabulary.",
                    },
                },
                "required": ["name", "type"],
            },
        },
        "relationships": {
            "type": "array",
            "description": "Directed relationships between extracted entities.",
            "items": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Source entity name (must appear in entities).",
                    },
                    "relationship": {
                        "type": "string",
                        "description": "Short snake_case predicate.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Target entity name (must appear in entities).",
                    },
                },
                "required": ["source", "relationship", "target"],
            },
        },
    },
    "required": ["entities", "relationships"],
}


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def make_bedrock_client(region: str, access_key_id: str = "", secret_access_key: str = ""):
    """
    Create a Bedrock Runtime boto3 client.

    Explicit key/secret are used when provided; otherwise boto3 falls back
    to its standard credential chain (env vars, ~/.aws, attached IAM role).
    """
    kwargs: dict = {"service_name": "bedrock-runtime", "region_name": region}
    if access_key_id and secret_access_key:
        kwargs["aws_access_key_id"] = access_key_id
        kwargs["aws_secret_access_key"] = secret_access_key
    return boto3.client(**kwargs)


# ---------------------------------------------------------------------------
# Extraction callable (Nova Pro)
# ---------------------------------------------------------------------------

def make_extraction_callable(
    client,
    model_id: str,
    max_retries: int = 3,
) -> Callable[[str], GraphExtraction]:
    """
    Return an llm_callable compatible with extract_triples.extract_graph.

    The callable receives the combined prompt string produced by
    build_extraction_prompt, splits out the window text, then calls Nova Pro
    via the Converse API with a forced tool-use so the response is always a
    structured JSON matching _GRAPH_TOOL_SCHEMA.
    """

    def _callable(prompt: str) -> GraphExtraction:
        # build_extraction_prompt returns  SYSTEM_INSTRUCTIONS + "\n\nTEXT:\n\n" + window
        marker = "\n\nTEXT:\n\n"
        window_text = (
            prompt.split(marker, 1)[1].rstrip("\n") if marker in prompt else prompt
        )

        for attempt in range(max_retries):
            try:
                response = client.converse(
                    modelId=model_id,
                    system=[{"text": SYSTEM_INSTRUCTIONS}],
                    messages=[
                        {"role": "user", "content": [{"text": window_text}]}
                    ],
                    toolConfig={
                        "tools": [
                            {
                                "toolSpec": {
                                    "name": "extract_knowledge_graph",
                                    "description": (
                                        "Extract named entities and relationships "
                                        "from corporate/CSR text into a structured "
                                        "knowledge graph."
                                    ),
                                    "inputSchema": {"json": _GRAPH_TOOL_SCHEMA},
                                }
                            }
                        ],
                        # Force the model to always call this tool.
                        "toolChoice": {"tool": {"name": "extract_knowledge_graph"}},
                    },
                )

                content = (
                    response.get("output", {})
                    .get("message", {})
                    .get("content", [])
                )
                for block in content:
                    tool_use = block.get("toolUse", {})
                    if tool_use.get("name") == "extract_knowledge_graph":
                        data = tool_use.get("input", {})
                        entities: list[Entity] = []
                        for e in data.get("entities", []):
                            try:
                                entities.append(
                                    Entity(
                                        name=e["name"],
                                        type=EntityType(e["type"]),
                                    )
                                )
                            except (ValueError, KeyError):
                                pass

                        relationships: list[Relationship] = []
                        for r in data.get("relationships", []):
                            try:
                                relationships.append(
                                    Relationship(
                                        source=r["source"],
                                        relationship=r["relationship"],
                                        target=r["target"],
                                    )
                                )
                            except (ValueError, KeyError):
                                pass

                        return GraphExtraction(
                            entities=entities, relationships=relationships
                        )

                # Tool block not found — return empty (validator will log it).
                return GraphExtraction(entities=[], relationships=[])

            except ClientError as exc:
                code = exc.response["Error"]["Code"]
                if code in ("ThrottlingException", "ServiceUnavailableException"):
                    wait = 2 ** (attempt + 2)  # 4 s, 8 s, 16 s
                    print(f"[bedrock] Throttled — retrying in {wait}s …")
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError(
            f"bedrock extraction: max retries ({max_retries}) exceeded"
        )

    return _callable


# ---------------------------------------------------------------------------
# Q&A completion (Nova Micro)
# ---------------------------------------------------------------------------

def answer_with_nova(
    client,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
) -> str:
    """
    Plain-text completion using any Nova model (typically Nova Micro for Q&A).

    Returns the model's text response stripped of leading/trailing whitespace.
    """
    response = client.converse(
        modelId=model_id,
        system=[{"text": system_prompt}],
        messages=[{"role": "user", "content": [{"text": user_prompt}]}],
        inferenceConfig={"temperature": temperature},
    )
    content = (
        response.get("output", {}).get("message", {}).get("content", [])
    )
    for block in content:
        if "text" in block:
            return block["text"].strip()
    return ""
