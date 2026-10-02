"""
Available tools:

send_message(message)
get_message_queue(agent)

"""

tools = [
    {
        "type": "function",
        "name": "send_message",
        "description": "Send message from one agent to another",
        "parameters": {
            "type": "object",
            "properties": {
                "sender": {
                    "type": "object",
                    "description": "The agent sending the message",
                },
                "receiver": {
                    "type": "object",
                    "description": "The agent receiving the message",
                },
                "content": {
                    "type": "string",
                    "description": "The content of the message",
                },
            },
            "required": ["sign"],
        },
    },
]
