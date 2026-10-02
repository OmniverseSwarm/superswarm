from .agent import Agent
from .context import Message


class Connection:
    def __init__(self, agent_a: Agent, agent_b: Agent):
        self.agent_a = agent_a
        self.agent_b = agent_b


class AgentGraph:
    """
    To create a connection between two agents, use the add_edge function.
    """

    def __init__(self):
        self.graph = {}

    def add_edge(self, agent1: Agent, agent2: Agent):
        """
        Adds a connection between one agent and another
        """

        assert agent1.uuid not in self.graph, f"Agent {agent1.name} is not in the graph"

        self.graph[agent1] = agent2

    def send_message(self, message: Message):
        """
        Sends a message to another agent
        """

        message.receiver.context_window.add_message(message)
