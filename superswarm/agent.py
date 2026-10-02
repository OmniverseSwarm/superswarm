from .context import ContextWindow, Message


class Agent:
    """
    Agent class.
    """

    def __init__(self, context_window):
        self.uuid = id(self)
        self.name = f"Agent_{self.uuid}"
        self.context_window = ContextWindow()  # Initializes with a message queue
        self.system_prompt = ""

    def craft_message(self):
        if not self.context_window.message_queue.empty():
            return self.context_window.message_queue.get()
        else:
            return None
