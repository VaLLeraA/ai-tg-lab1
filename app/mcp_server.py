"""Собственный MCP 2 сервер stdio; stdout зарезервирован протоколом."""

import asyncio
import logging
import os
from contextlib import asynccontextmanager

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from app.config import Settings
from app.db import create_pool
from app.lab2_models import INPUT_MODELS, OUTPUT_MODELS, AgentError
from app.lab2_repository import AgentRepository
from app.materials import (
    MaterialService,
    MaterialsResult,
    SearchArgs,
)
from app.mcp_auth import verify_capability
from app.tool_services import ScheduleService, WeatherService

logger = logging.getLogger(__name__)

DESCRIPTIONS = {
    "get_weather": "Текущая погода, температура, ветер и условия в городе. "
    "Также для вопроса о зонте. city: именительный падеж; если указана страна, "
    "сохраняй её через запятую. При выборе из вариантов обязательно сохрани также выбранную "
    "область: city = «город, страна, область». Не отбрасывай область из ответа пользователя. "
    "Не угадывай город. Только чтение.",
    "get_schedule": "Занятия пользователя на конкретную дату YYYY-MM-DD. "
    "Сегодня/завтра вычисляй по доверенному текущему времени. Только чтение.",
    "add_reminder": "Подготовить напоминание: text — только содержание без слова Напомни; "
    "remind_at — точные ISO дата и время с offset сохранённого часового пояса. "
    "Неполную дату/время уточни. Приложение запросит подтверждение перед созданием.",
    "search_materials": "Поиск только по фиксированному корпусу учебных материалов. "
    "Не открывает произвольные файлы и пути.",
}

TOOL_PRESENTATIONS = {
    "get_weather": {
        "title": "Погода",
        "icon": "🌦️",
        "summary": "Температура, погодные условия и ветер в выбранном городе.",
        "example": "Какая сейчас погода в Воронеже?",
    },
    "get_schedule": {
        "title": "Расписание",
        "icon": "📚",
        "summary": "Занятия на нужную дату, время и место проведения.",
        "example": "Какие занятия у меня завтра?",
    },
    "add_reminder": {
        "title": "Напоминания",
        "icon": "🔔",
        "summary": "Сохранение напоминания после вашего подтверждения.",
        "example": "Через два часа напомни сделать перерыв.",
    },
    "search_materials": {
        "title": "Учебные материалы",
        "icon": "📖",
        "summary": "Поиск по фиксированному корпусу учебных документов.",
        "example": "Найди в материалах информацию про MCP.",
    },
}


MCP_INPUT_MODELS = {**INPUT_MODELS, "search_materials": SearchArgs}
MCP_OUTPUT_MODELS = {**OUTPUT_MODELS, "search_materials": MaterialsResult}


def tool_definitions() -> list[types.Tool]:
    return [
        types.Tool(
            name=name,
            title=TOOL_PRESENTATIONS[name]["title"],
            description=description,
            meta={"ui": TOOL_PRESENTATIONS[name]},
            input_schema=MCP_INPUT_MODELS[name].model_json_schema(),
            output_schema=MCP_OUTPUT_MODELS[name].model_json_schema(),
            annotations=types.ToolAnnotations(
                read_only_hint=name != "add_reminder", destructive_hint=False, idempotent_hint=True
            ),
        )
        for name, description in DESCRIPTIONS.items()
    ]


def make_server(
    settings: Settings,
    secret: str,
    *,
    weather=None,
    schedule=None,
    repository=None,
    materials=None,
):
    weather = weather or WeatherService(settings.weather_timeout)
    schedule = schedule or ScheduleService(settings.schedule_path, settings.schedule_timezone)
    materials = materials or MaterialService()

    @asynccontextmanager
    async def lifespan(server):
        if repository is not None:
            yield repository
        else:
            pool = await create_pool(settings)
            try:
                repo = AgentRepository(pool)
                await repo.initialize()
                yield repo
            finally:
                await pool.close()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=tool_definitions())

    async def call_tool(ctx, params):
        try:
            if params.name not in MCP_INPUT_MODELS:
                raise AgentError("unknown_tool")
            args = MCP_INPUT_MODELS[params.name].model_validate(params.arguments or {}, strict=True)
            if params.name == "get_weather":
                result = await weather.weather(args.city)
            elif params.name == "get_schedule":
                result = schedule.day(args.date)
            elif params.name == "search_materials":
                result = materials.search(args)
            else:
                meta = (ctx.meta or {}).get("lab2", {})
                action_id = verify_capability(secret, meta)
                result = await ctx.lifespan_context.complete(action_id, args)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=result.model_dump_json())],
                structured_content=result.model_dump(mode="json"),
            )
        except (AgentError, ValidationError) as exc:
            code = str(exc) if isinstance(exc, AgentError) else "validation"
            logger.warning("MCP tool rejected tool=%s code=%s", params.name, code)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="invalid_or_denied")], is_error=True
            )
        except Exception as exc:
            # Не логируем текст исключения, аргументы или DSN.
            logger.error(
                "MCP tool failed tool=%s error_type=%s",
                params.name,
                type(exc).__name__,
            )
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="service_unavailable")], is_error=True
            )

    async def list_resources(ctx, params):
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri="schedule://current-week",
                    name="Расписание текущей недели",
                    mime_type="application/json",
                ),
                types.Resource(
                    uri="materials://catalog",
                    name="Каталог учебных материалов",
                    mime_type="application/json",
                ),
            ]
        )

    async def read_resource(ctx, params):
        uri = str(params.uri)
        if uri == "schedule://current-week":
            value = schedule.week().model_dump_json()
        elif uri == "materials://catalog":
            value = materials.catalog().model_dump_json()
        else:
            raise ValueError("unknown_resource")
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=params.uri,
                    mime_type="application/json",
                    text=value,
                )
            ]
        )

    return Server(
        "student-tools",
        version="2.0",
        lifespan=lifespan,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_read_resource=read_resource,
    )


async def main():
    # Не загружаем .env и LLM/Telegram ключи в дочерний процесс.
    values = dict(os.environ)
    values["BOT_TOKEN"] = "123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk"
    settings = Settings.load(os.devnull, environ=values)
    server = make_server(settings, os.environ.get("MCP_ACTION_SECRET", ""))
    logging.basicConfig(level=logging.WARNING)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
