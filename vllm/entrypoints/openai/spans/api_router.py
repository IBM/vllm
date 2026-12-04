# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``/v1/query/execute``: run an spnl span query.

Only registered when ``VLLM_V1_SPANS_ENABLED=True``. The query is tokenized by
spnl (which inserts the span PLUS/CROSS tokens and pads spans to block
boundaries) and is then executed either as a completion request or directly
against the engine as a chat-style generation.
"""

import time
import uuid
from http import HTTPStatus
from typing import cast

from fastapi import APIRouter, Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

import vllm.envs as envs
from vllm import SamplingParams
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponse,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.utils.api_utils import load_aware_call, with_cancellation
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.outputs import CompletionOutput

logger = init_logger(__name__)

router = APIRouter()

# Token spnl uses to pad spans out to KV-cache block boundaries.
PAD_TOKEN = 27

_spnl_state = None


def _spnl():
    global _spnl_state
    try:
        import spnl
    except ImportError as e:
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED.value,
            detail="/v1/query/execute requires `pip install 'spnl>=0.21.0'`",
        ) from e

    if _spnl_state is None:
        _spnl_state = spnl.init(10)
    return spnl, _spnl_state


def _optional_token(value: int) -> int | None:
    return value if value >= 0 else None


def _wrap(prompt: list[int] | list[list[int]]) -> TokensPrompt | list[TokensPrompt]:
    if prompt and isinstance(prompt[0], list):
        return [TokensPrompt(prompt_token_ids=cast(list[int], p)) for p in prompt]
    return TokensPrompt(prompt_token_ids=cast(list[int], prompt))


async def _execute_completion(q, stream: bool, raw_request: Request):
    request = CompletionRequest(
        model=q.model,
        max_tokens=q.max_tokens,
        temperature=q.temperature,
        prompt=q.inputs,
        stream=stream,
    )
    handler = raw_request.app.state.openai_serving_completion
    if handler is None:
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND.value,
            detail="The model does not support Completions API",
        )

    try:
        generator = await handler.create_completion(request, raw_request)
    except OverflowError as e:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)
        ) from e
    except Exception as e:
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value, detail=str(e)
        ) from e

    if isinstance(generator, ErrorResponse):
        return JSONResponse(
            content=generator.model_dump(), status_code=generator.error.code
        )
    if isinstance(generator, CompletionResponse):
        return JSONResponse(content=generator.model_dump())
    return StreamingResponse(content=generator, media_type="text/event-stream")


@router.post("/v1/query/execute")
@with_cancellation
@load_aware_call
async def execute_query(
    raw_request: Request,
    query: str = Body(..., media_type="text/plain"),
    stream: bool = False,
):
    spnl, spnl_state = _spnl()
    req = spnl.tokenize_query(
        spnl_state,
        query,
        PAD_TOKEN,
        _optional_token(envs.VLLM_V1_SPANS_TOKEN_CROSS),
        _optional_token(envs.VLLM_V1_SPANS_TOKEN_PLUS),
        raw_request.app.state.vllm_config.cache_config.block_size,
    )

    match req:
        case spnl.TokenizedQuery.TokenizedChatCompletionQuery(q):
            req = q
        case spnl.TokenizedQuery.CompletionRequest(q):
            return await _execute_completion(q, stream, raw_request)

    n = 1 if req.n <= 0 else req.n
    sampling_params = SamplingParams(
        n=n,
        temperature=req.temperature if req.temperature is not None else 0,
        max_tokens=req.max_tokens if req.max_tokens else 2048,
    )
    request_id = raw_request.headers.get("X-Request-Id") or uuid.uuid4().hex
    client = raw_request.app.state.engine_client
    generator = client.generate(_wrap(req.messages), sampling_params, request_id)

    if stream:

        async def stream_generator():
            output_idx = [0] * n
            async for res in generator:
                yield ChatCompletionStreamResponse(
                    id=request_id,
                    object="chat.completion.chunk",
                    created=int(time.time()),
                    model=req.model,
                    choices=[
                        ChatCompletionResponseStreamChoice(
                            index=output.index,
                            delta=DeltaMessage(
                                role="assistant",
                                content=output.text[output_idx[output.index] :],
                            ),
                            finish_reason=output.finish_reason,
                            stop_reason=output.stop_reason,
                        )
                        for output in res.outputs
                    ],
                ).model_dump_json(exclude_unset=True)
                for output in res.outputs:
                    output_idx[output.index] = len(output.text)

        return StreamingResponse(
            content=stream_generator(), media_type="text/event-stream"
        )

    outputs: list[CompletionOutput | None] = [None] * n
    num_prompt_tokens = 0
    async for res in generator:
        num_prompt_tokens = len(res.prompt_token_ids or [])
        for output in res.outputs:
            outputs[output.index] = output

    final = [o for o in outputs if o is not None]
    num_generated_tokens = sum(len(o.token_ids) for o in final)
    response = ChatCompletionResponse(
        id=request_id,
        created=int(time.time()),
        model=req.model,
        choices=[
            ChatCompletionResponseChoice(
                index=o.index,
                message=ChatMessage(role="assistant", content=o.text),
                finish_reason=o.finish_reason,
                stop_reason=o.stop_reason,
            )
            for o in final
        ],
        usage=UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
        ),
    )
    return JSONResponse(content=response.model_dump())


def attach_router(app: FastAPI) -> None:
    app.include_router(router)
