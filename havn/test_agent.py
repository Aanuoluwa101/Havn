from groq import Groq
from havn.config import GROQ_EXTRACTION_MODEL, load_settings
import json
import sys 
from pathlib import Path


if not __package__:
    # Run as a plain file (python havn/ingest.py): put the project root on the path so
    # the `havn` package imports below resolve.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

client = Groq(api_key=load_settings().groq_api_key, max_retries=6) # later we'll switch to using the structured call we already wrote - probably making schema optional cause I don't think we need it here

MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = """
You are a helpful assistant
"""

def add_two_numbers(num_1: float, num_2: float) -> str:
    "A function that returns the sum of two numbers"
    try:
        return str(num_1 + num_2)
    except Exception as e:
        return f"Error {str(e)}"

add_two_numbers_tool_schema = {
  "type": "function",
  "function": {
    "name": "add_two_numbers",
    "description": "Add two numbers and return their sum",
    "parameters": {
      "type": "object",
      "properties": {
        "num_1": {
          "type": "number",
          "description": "The first number for the addition"
        },
        "num_2": {
            "type": "number",
            "description": "The second number for the addition"
        }
      },
      "required": ["num_1", "num_2"]
    }
  }
}

available_functions = {
    "add_two_numbers": add_two_numbers
}

def execute_tool_call(tool_call):
    function = available_functions.get(tool_call.function.name) 
    arguments = json.loads(tool_call.function.arguments)

    if function:
        return function(**arguments) 
    return ""
    
    
messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": "what is the sum of 2 and six and 10"
        }
    ]


response = client.chat.completions.create(
    model=MODEL,
    messages = messages,
    tools=[add_two_numbers_tool_schema]
)

while response.choices[0].message.tool_calls:
    # append response message to list of messages
    print("Found tools")
    response_message = response.choices[0].message
    messages.append(response_message)

    for tool_call in response_message.tool_calls:
        print(f"Calling {tool_call.function.name}")
        tool_output = execute_tool_call(tool_call) 

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": tool_output
        })

    response = client.chat.completions.create(
        model=MODEL,
        messages = messages,
        tools=[add_two_numbers_tool_schema]
    )

print("No more tools")
print("final response: ", response.choices[0].message.content)