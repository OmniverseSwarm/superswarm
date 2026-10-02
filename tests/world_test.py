from ..superswarm.context import World
from ..superswarm.agent import Agent
from ..superswarm.context import Message, ContextWindow


def test_world_send_message():
    world = World()  # creates a world WITH an agent graph

    agent1 = Agent(context_window=ContextWindow())
    agent2 = Agent(context_window=ContextWindow())

    world.agents.add_edge(agent1, agent2)
    message = Message(sender=agent1, receiver=agent2, content="Hello, Agent 2!")
    world.agents.send_message(agent2, message)

    # assert that the message queue of the context window of agent2 has the message
    assert message in agent2.context_window.message_queue


test_world_send_message()
