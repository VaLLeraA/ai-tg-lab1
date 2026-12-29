"""MCP discovery и проверка контрактов; доверенные metadata отделены от arguments."""

import asyncio
import logging
import secrets
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import jsonschema
from mcp import Client, StdioServerParameters, types

from app.config import Settings
from app.lab2_models import AgentError
from app.mcp_auth import capability

logger = logging.getLogger(__name__)


class ToolGateway:
    def __init__(self, client, secret: str, timeout: int):
        self.client, self.secret, self.timeout = client, secret, timeout
        self.tools = {}
        self.resources = []
        self.available = False
        self._refresh_lock = asyncio.Lock()

    async def _discover(self):
        tools_result = await self.client.list_tools(cache_mode="refresh")
        resources_result = await self.client.list_resources(cache_mode="refresh")

        tools = {tool.name: tool for tool in tools_result.tools}
        for tool in tools.values():
            if not tool.output_schema:
                raise AgentError("missing_output_schema")
            jsonschema.Draft202012Validator.check_schema(tool.input_schema)
            jsonschema.Draft202012Validator.check_schema(tool.output_schema)

        resources = [str(resource.uri) for resource in resources_result.resources]
        required_resources = {"schedule://current-week", "materials://catalog"}
        if not required_resources.issubset(resources):
            raise AgentError("missing_resource")

        # Публикуем новый набор только после успешной проверки целиком.
        self.tools = tools
        self.resources = resources
        self.available = True

    async def discover(self):
        async with self._refresh_lock:
            await self._discover()

    async def refresh(self):
        async with self._refresh_lock:
            try:
                await self._discover()
            except Exception:
                self.available = False
                self.tools = {}
                self.resources = []
                logger.warning("MCP refresh failed; code=discovery")
                raise AgentError("mcp_unavailable") from None

    async def read(self, uri):
        if not self.available or uri not in self.resources:
            raise AgentError("unknown_resource")
        try:
            result = await self.client.read_resource(uri, cache_mode="refresh")
            if len(result.contents) != 1:
                raise AgentError("invalid_resource_result")
            content = result.contents[0]
            if (
                not isinstance(content, types.TextResourceContents)
                or not isinstance(content.text, str)
                or content.mime_type != "application/json"
            ):
                raise AgentError("invalid_resource_result")
            return content.text
        except AgentError:
            raise
        except Exception:
            logger.warning("MCP resource read failed; code=connection_or_protocol")
            raise AgentError("mcp_unavailable") from None

    def schemas(self):
        if not self.available:
            return []
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in self.tools.values()
        ]

    def validate(self, name, args):
        if not self.available:
            raise AgentError("mcp_unavailable")
        if name not in self.tools:
            raise AgentError("unknown_tool")
        try:
            jsonschema.validate(args, self.tools[name].input_schema)
        except jsonschema.ValidationError:
            raise AgentError("invalid_arguments") from None

    async def call(self, name, args, action_id=None):
        self.validate(name, args)
        tool = self.tools[name]
        meta = {"lab2": capability(self.secret, action_id)} if action_id else None
        try:
            result = await self.client.call_tool(
                name, args, read_timeout_seconds=self.timeout, meta=meta
            )
            if result.is_error:
                raise AgentError("tool_failed")
            data = result.structured_content
            jsonschema.validate(data, tool.output_schema)
            return data
        except AgentError:
            raise
        except jsonschema.ValidationError:
            raise AgentError("invalid_tool_result") from None
        except Exception:
            self.available = False
            logger.warning("MCP request failed; code=connection_or_protocol")
            raise AgentError("mcp_unavailable") from None


def server_parameters(settings: Settings, secret: str):
    env = {
        "POSTGRES_HOST": settings.postgres_host,
        "POSTGRES_PORT": str(settings.postgres_port),
        "POSTGRES_DB": settings.postgres_db,
        "POSTGRES_USER": settings.postgres_user,
        "POSTGRES_PASSWORD": settings.postgres_password,
        "SCHEDULE_PATH": settings.schedule_path,
        "SCHEDULE_TIMEZONE": settings.schedule_timezone,
        "WEATHER_TIMEOUT": str(settings.weather_timeout),
        "MCP_ACTION_SECRET": secret,
        "PYTHONUTF8": "1",
    }
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env=env,
        cwd=str(Path(__file__).resolve().parents[1]),
    )


@asynccontextmanager
async def connect_gateway(settings: Settings):
    secret = secrets.token_urlsafe(48)
    gateway = ToolGateway(None, secret, settings.mcp_timeout)
    # Стек открывается/закрывается одной задачей: важно для anyio stdio.
    async with AsyncExitStack() as stack:
        try:
            client = await stack.enter_async_context(
                Client(
                    server_parameters(settings, secret), read_timeout_seconds=settings.mcp_timeout
                )
            )
            gateway.client = client
            await gateway.discover()
        except Exception:
            logger.warning("MCP connection failed; code=startup_or_discovery")
        yield gateway
