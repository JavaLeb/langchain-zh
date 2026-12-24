import pytest
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from model_identifiers import llama3dot2_3b_identifier


def get_weather(city: str) -> str:
    """
    get weather data.
    """
    return f'{city} is sunny'


@pytest.mark.integration
def test_agent_with_real_model():
    agent = create_agent(llama3dot2_3b_identifier, tools=[get_weather])
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in SF?")]
    })
    assert len(result["messages"]) > 1
