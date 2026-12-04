import re
from collections.abc import Mapping
from functools import lru_cache
from typing import Final

import regex

from litellm._logging import verbose_proxy_logger

_DNL_DATA_PLANE_ROUTES: Final = (
    "/engines/{model}/chat/completions",
    "/openai/deployments/{model}/chat/completions",
    "/chat/completions",
    "/v1/chat/completions",
    "/cursor/chat/completions",
    "/engines/{model}/completions",
    "/openai/deployments/{model}/completions",
    "/completions",
    "/v1/completions",
    "/engines/{model}/embeddings",
    "/openai/deployments/{model}/embeddings",
    "/embeddings",
    "/v1/embeddings",
    "/images/generations",
    "/v1/images/generations",
    "/images/edits",
    "/v1/images/edits",
    "/videos",
    "/v1/videos",
    "/videos/{video_id}",
    "/v1/videos/{video_id}",
    "/videos/{video_id}/content",
    "/v1/videos/{video_id}/content",
    "/videos/{video_id}/remix",
    "/v1/videos/{video_id}/remix",
    "/audio/transcriptions",
    "/v1/audio/transcriptions",
    "/audio/speech",
    "/v1/audio/speech",
    "/moderations",
    "/v1/moderations",
    "/v1/batches",
    "/batches",
    "/v1/batches/{batch_id}",
    "/batches/{batch_id}",
    "/v1/batches/{batch_id}/cancel",
    "/batches/{batch_id}/cancel",
    "/v1/files",
    "/files",
    "/v1/files/{file_id}",
    "/files/{file_id}",
    "/v1/files/{file_id}/content",
    "/files/{file_id}/content",
    "/fine_tuning/jobs",
    "/v1/fine_tuning/jobs",
    "/fine_tuning/jobs/{fine_tuning_job_id}/cancel",
    "/v1/fine_tuning/jobs/{fine_tuning_job_id}/cancel",
    "/assistants",
    "/v1/assistants",
    "/v1/assistants/{assistant_id}",
    "/assistants/{assistant_id}",
    "/threads",
    "/v1/threads",
    "/threads/{thread_id}",
    "/v1/threads/{thread_id}",
    "/threads/{thread_id}/messages",
    "/v1/threads/{thread_id}/messages",
    "/threads/{thread_id}/runs",
    "/v1/threads/{thread_id}/runs",
    "/models",
    "/v1/models",
    "/utils/token_counter",
    "/utils/transform_request",
    "/rerank",
    "/v1/rerank",
    "/v2/rerank",
    "/realtime",
    "/v1/realtime",
    "/openai/v1/realtime",
    "/realtime?{model}",
    "/v1/realtime?{model}",
    "/openai/v1/realtime?{model}",
    "/responses",
    "/v1/responses",
    "/responses/{response_id}",
    "/v1/responses/{response_id}",
    "/responses/{response_id}/input_items",
    "/v1/responses/{response_id}/input_items",
    "/responses/{response_id}/cancel",
    "/v1/responses/{response_id}/cancel",
    "/vector_stores",
    "/v1/vector_stores",
    "/vector_stores/{vector_store_id}/search",
    "/v1/vector_stores/{vector_store_id}/search",
    "/vector_stores/{vector_store_id}/files",
    "/v1/vector_stores/{vector_store_id}/files",
    "/vector_stores/{vector_store_id}/files/{file_id}",
    "/v1/vector_stores/{vector_store_id}/files/{file_id}",
    "/vector_stores/{vector_store_id}/files/{file_id}/content",
    "/v1/vector_stores/{vector_store_id}/files/{file_id}/content",
    "/vector_store/list",
    "/v1/vector_store/list",
    "/search",
    "/v1/search",
    "/search/{search_tool_name}",
    "/v1/search/{search_tool_name}",
    "/ocr",
    "/v1/ocr",
    "/containers",
    "/v1/containers",
    "/containers/*",
    "/v1/containers/*",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/skills",
    "/v1/skills/{skill_id}",
    "/v1beta/models/{model_name:path}:countTokens",
    "/v1beta/models/{model_name:path}:generateContent",
    "/v1beta/models/{model_name:path}:streamGenerateContent",
    "/models/{model_name:path}:countTokens",
    "/models/{model_name:path}:generateContent",
    "/models/{model_name:path}:streamGenerateContent",
    "/interactions",
    "/v1beta/interactions",
    "/interactions/{interaction_id}",
    "/v1beta/interactions/{interaction_id}",
    "/interactions/{interaction_id}/cancel",
    "/v1beta/interactions/{interaction_id}/cancel",
    "/v1beta/agents",
    "/v1beta/agents/{name}",
    "/v1beta/agents/{name}/versions",
    "/openai/responses",
    "/openai/v1/responses",
    "/openai/v1/responses/{response_id}",
    "/openai/v1/responses/{response_id}/input_items",
    "/openai/v1/responses/{response_id}/cancel",
    "/responses/input_tokens",
    "/v1/responses/input_tokens",
    "/openai/v1/responses/input_tokens",
    "/openai/responses/{response_id}",
    "/openai/responses/{response_id}/input_items",
    "/openai/responses/{response_id}/cancel",
    "/openai/responses/input_tokens",
    "/decisions",
    "/v1/decisions",
    "/openai/v1/decisions",
    "/openai/decisions",
)


def dnl_data_plane_is_open(route: str, settings: Mapping[str, object], *, custom_auth: bool) -> bool:
    if settings.get("dnl_unauthenticated_llm_routes") is not True or custom_auth:
        return False
    if any(settings.get(key) for key in ("enable_jwt_auth", "enable_oauth2_auth", "enable_oauth2_proxy_auth")):
        return False
    from litellm.proxy.auth.route_checks import RouteChecks

    return RouteChecks.check_route_access(route=route, allowed_routes=_DNL_DATA_PLANE_ROUTES)


_ALIAS_SHAPE: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")
_ALIAS_TIMEOUT_SECONDS: Final = 0.01


@lru_cache(maxsize=8)
def _alias_pattern(pattern: str) -> regex.Pattern[str] | None:
    try:
        return regex.compile(pattern)
    except regex.error:
        verbose_proxy_logger.error("Invalid dnl_logged_key_alias_pattern; spend-log keys stay hashed")
        return None


def dnl_service_alias(bearer: object, settings: Mapping[str, object]) -> str | None:
    pattern: Final = settings.get("dnl_logged_key_alias_pattern")
    if not isinstance(pattern, str) or not pattern:
        return None
    if not isinstance(bearer, str) or not _ALIAS_SHAPE.fullmatch(bearer):
        return None
    compiled: Final = _alias_pattern(pattern)
    if compiled is None:
        return None
    try:
        return bearer if compiled.fullmatch(bearer, timeout=_ALIAS_TIMEOUT_SECONDS) else None
    except TimeoutError:
        return None


def dnl_spend_log_alias(metadata: Mapping[str, object]) -> str | None:
    alias: Final = metadata.get("user_api_key_alias")
    if metadata.get("user_api_key_dnl_bypass") is not True or alias != metadata.get("user_api_key_hash"):
        return None
    from litellm.proxy.proxy_server import general_settings_view

    return dnl_service_alias(alias, general_settings_view())
