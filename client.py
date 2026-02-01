import asyncio
import os
from typing import List, Dict, Any

from anthropic import Anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from dotenv import load_dotenv
load_dotenv()

# Configuración técnica
LLM_MODEL = os.getenv("LLM_MODEL")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
URL = os.getenv("URL")
EMAIL = os.getenv("EMAIL")
PASSWORD = os.getenv("PASSWORD")


class TokenTrackingMCPClient:
    def __init__(self):
        self.anthropic = Anthropic(api_key=ANTHROPIC_API_KEY)
        self.server_params = StdioServerParameters(
            command="npx",
            args=["-y", "@playwright/mcp@latest"],
            env=os.environ.copy()
        )
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def track_usage(self, response):
        """Acumula el gasto de tokens de cada llamada al LLM."""
        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens
        print(
            f"   [Subtotal] Input: {response.usage.input_tokens} | Output: {response.usage.output_tokens}")

    async def run_flow(self, prompt: str):
        print("[*] Iniciando flujo MCP con Playwright...")

        async with stdio_client(self.server_params) as (read, write):
            async with ClientSession(read, write) as session:
                # 1. Inicializar sesión MCP
                await session.initialize()

                # 2. Obtener herramientas disponibles para pasárselas al LLM
                mcp_tools = await session.list_tools()

                # Convertir herramientas de MCP al formato que Anthropic entiende
                anthropic_tools = [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.inputSchema
                    }
                    for tool in mcp_tools.tools
                ]

                # 3. Bucle de Razonamiento (Agent Loop)
                messages = [{"role": "user", "content": prompt}]

                while True:
                    # Llamada al LLM
                    response = self.anthropic.messages.create(
                        model=LLM_MODEL,
                        max_tokens=2096,
                        tools=anthropic_tools,
                        messages=messages
                    )

                    self.track_usage(response)

                    # Añadir respuesta del asistente al historial
                    messages.append(
                        {"role": "assistant", "content": response.content})

                    # Si el LLM no quiere usar más herramientas, terminamos
                    tool_calls = [
                        c for c in response.content if c.type == "tool_use"]
                    if not tool_calls:
                        break

                    # Procesar cada llamada a herramienta que el LLM solicitó
                    for tool_call in tool_calls:
                        tool_name = tool_call.name
                        tool_args = tool_call.input

                        print(
                            f"[*] Ejecutando herramienta MCP: {tool_name}...")

                        # Ejecutar la herramienta en el servidor MCP de Playwright
                        result = await session.call_tool(tool_name, tool_args)

                        # El resultado de la herramienta se devuelve al LLM
                        # Nota: MCP devuelve una lista de contenidos
                        tool_result_content = result.content[0].text

                        # Limitar el log del resultado para no ensuciar la consola
                        print(
                            f"    [Resultado] {tool_result_content[:100]}...")

                        messages.append({
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": tool_call.id,
                                    "content": tool_result_content,
                                }
                            ],
                        })

                print("\n" + "="*30)
                print("RESUMEN DE CONSUMO")
                print("="*30)
                print(f"Tokens de Entrada: {self.total_input_tokens}")
                print(f"Tokens de Salida: {self.total_output_tokens}")
                print(
                    f"Total: {self.total_input_tokens + self.total_output_tokens}")
                # Cálculo estimado de coste (Precios actuales de Claude 3.5 Sonnet)
                cost = (self.total_input_tokens * 3 / 1_000_000) + \
                    (self.total_output_tokens * 15 / 1_000_000)
                print(f"Coste estimado: ${cost:.4f}")
                print("="*30)

                return messages[-1]["content"]


async def main():
    client = TokenTrackingMCPClient()
    prompt = (f"""
        You are an AI assistant that will be performing web automation tasks. You will need to navigate to a specific website, log in, interact with UI elements, apply filters, and extract data.

        Here are the steps you need to follow:

        1. Navigate to the URL: {URL}

        2. Log in using these credentials:
        - Email: {EMAIL}
        - Password: {PASSWORD}

        3. Open the menu by:
        - find de parent element <div id='header'> and then find the element <div id='menuButtonOpen'>
        - Clicking on it
        - Once the menu opens, locate and click on the 'Programación' submenu item (li element with class='ui-calendar selected')

        4. Navigate to the Filters section:
        - In the 'Booking types' section, verify that 'Seleccionar todo' (Select all) is checked
        - Then UNCHECK the following options: 'Maintenance', 'Not available', and 'Canceled'
        - All other booking types should remain selected

        5. Apply the filter by clicking the 'Ok' button

        6. Extract all elements that contain class='react-draggable' and return them as an array

        Important notes:
        - Wait for each page/element to fully load before proceeding to the next step
        - If any step fails, note which step failed and why
        - Be precise with element selectors (use the exact id and class names provided)

        Before executing, use your scratchpad to think through any potential issues:

        <scratchpad>
        Think through each step:
        - Can you access the website?
        - Are the credentials correct?
        - Can you locate each UI element mentioned?
        - Are there any timing issues to consider (waiting for elements to load)?
        - How will you structure the array output?
        </scratchpad>

        After completing all steps, provide your output in the following format:

        <result>
        [Provide the array of all elements with class='react-draggable'. If you cannot complete the task, explain which step failed and why.]
        </result>
    """)
    result = await client.run_flow(prompt)
    print(f"\nRespuesta final del Agente:\n{result}")

if __name__ == "__main__":
    asyncio.run(main())
