import queue


class Message:
    def __init__(self, sender, receiver, content):
        self.sender = sender
        self.content = content
        self.receiver = receiver


class ContextWindow:
    def __init__(self):
        self.window = ""  # string representint the full context window of the agent
        self.message_queue = queue.Queue()

    def clear(self):
        self.message_queue.empty()

    def add_message(self, message: Message):
        self.message_queue.put(message)
