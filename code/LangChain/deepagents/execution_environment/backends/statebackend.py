from deepagents import create_deep_agent
from deepagents.backends import StateBackend
from model_identifiers import llama3dot2_3b_identifier

# By default we provide a StateBackend
agent = create_deep_agent(model=llama3dot2_3b_identifier)

# Under the hood, it looks like
agent2 = create_deep_agent(
    model=llama3dot2_3b_identifier,
    backend=StateBackend(),
)
