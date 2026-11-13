"""Model-free decision functions: (agent, messages, peers) -> Action. Model decisions live in APIController."""

from .world import Action


def scripted(agent, messages, peers):
    """Hardcoded decisions for the seal scenario, for testing without a model."""
    last = messages[-1]
    if agent.id == "alpha":
        if last.sender == "user":
            return Action(kind="send", target="beta", content=last.content)
        if last.sender == "beta":
            return Action(kind="send", target="gamma", content="Assess supplies.")
        reports = [m.content for m in agent.history + messages if m.sender not in ("user", agent.id)]
        return Action(kind="finish", content=" ".join(reports))
    if agent.id == "beta":
        return Action(kind="send", target="alpha", content="Contain the hazard before recovery.")
    return Action(kind="send", target="alpha", content="Herbal stocks are low.")
