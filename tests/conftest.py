import os

# Tests run the agent against a fake model: never send those traces to Langfuse.
os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
