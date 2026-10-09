from .agent_graph import AgentGraph
from .context import Message
from .agent import Agent

from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

MODEL_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")


class Document:
    def __init__(self, content):
        self.content = content  # markdown content
        self.id = id(self)


world1 = Document(content="""

# World Context: The Shrouded Expanse of Aethelgard

## Overview
Aethelgard is a high-fantasy realm recovering from the "Sundering," a cataclysmic magical event that fractured the continent into floating landmasses and mist-choked lowlands. Magic is volatile, and ancient ruins hold relics of a lost civilization known as the Architects.

## Key Factions
*   **The Iron Syndicate:** Merchants and mercenaries controlling the Sky-Ports. They value profit, trade routes, and technological ingenuity.
*   **The Order of the Veiled Moon:** Monastic zealots who safeguard sacred shrines and seek to suppress dangerous, unstable magic.
*   **The Wild-Wardens:** Druidic rangers and beast-tamers protecting the overgrown deep-forests from industrial and magical exploitation.

## Current Crisis
An ancient seal guarding the subterranean Abyss of Kora-Thul is weakening. Ley lines are fluctuating wildly, causing unnatural weather phenomena, aggressive wildlife mutations, and the spontaneous awakening of dormant Guardian Constructs.

## Regional Directives for Ingestion
*   **Sector Alpha (The Sky-Ports):** Focus on resource tracking, economic fluctuations, and diplomatic negotiations.
*   **Sector Beta (The Mist-Lowlands):** Focus on hazard mitigation, ley-line monitoring, and artifact recovery.
*   **Sector Gamma (The Deep-Forests):** Focus on territorial defense, wildlife containment, and gathering herbal components.
""")


class World:

    def __init__(self):
        """
        Every iteration of the simulation, each agent will send a message to another agent, given context about the world.
        We do a graph traversal to determine which agents have messages in their queue.
        Each iteration, we pop the queue of an agent and if it needs to send a message, it sends it to the other agent.
        """
        self.agents = AgentGraph()
        self.iterations = 10
        self.documents: list[Document] = [world1]
        self.think()

    def get_agent_by_id(self, agent_id):
        for agent in self.agents.graph.keys():
            if agent.uuid == agent_id:
                return agent
        return None

    def generate_contexts(self):
        for agent_id in self.agents.graph.keys():
            agent = self.get_agent_by_id(agent_id)
            # generate dummy messages
            agent.context_window.context = (
                "Hello, I am agent {}. I am here to help you with your tasks.".format(
                    agent_id
                )
            )

            # TODO: LLM call
            pass

    def think(self):
        """
        For each agent in the graph, think about the world environment, message queue, and come up with these actions:

        1. Do nothing
        2. send message to another agent
        3. update our context window with new information

        This is done between iterations, and at world initialization.
        """
        for agent_id, connected_agent_id in self.agents.graph.items():
            agent: Agent = self.get_agent_by_id(agent_id)
            connected_agent = self.get_agent_by_id(connected_agent_id)
            if agent and connected_agent:
                message = agent.craft_message()
                if message:
                    # TODO: LLM call to determine what to do with the message
                    # For now, we will just send the message to the connected agent
                    agent.send_message(
                        Message(
                            sender=agent,
                            content=message.content,
                            receiver=connected_agent,
                        )
                    )

    def tick(self):
        for _ in range(self.iterations):
            self.think()
