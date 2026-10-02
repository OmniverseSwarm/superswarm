import queue
from openai import OpenAI

from superswarm.agent import Agent
from superswarm.context import ContextWindow, Message
from superswarm.world import World

import time



if __name__ == "__main__":
    world = World()  # creates a world WITH an agent graph
    world.generate_contexts()

    agent1 = Agent(context_window=ContextWindow())
    agent2 = Agent(context_window=ContextWindow())

    world.agents.add_edge(agent1, agent2)

    while 1:
        time.sleep(2)
        world.think()

        print(world.agents.graph[agent1].context_window.window)
