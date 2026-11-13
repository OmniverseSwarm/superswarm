import threading

from superswarm.world import Action, Agent, Message, World


def star():
    ids = ["hub", "a", "b", "c"]
    edges = [("hub", p) for p in ids[1:]] + [(p, "hub") for p in ids[1:]]
    world = World([Agent(i, "role", "context") for i in ids], edges)
    world.agents["hub"].inbox.append(Message("user", "hub", "go"))
    return world


def test_agents_in_a_tick_decide_concurrently():
    barrier = threading.Barrier(3, timeout=5)  # only passes if a, b and c are deciding at once

    def decide(agent, messages, peers):
        if agent.id == "hub":
            if messages[-1].sender == "user":
                return [Action(kind="send", target=p, content="report") for p in sorted(peers)]
            heard = {m.sender for m in agent.history + messages}
            return Action(kind="finish", content="done") if heard >= set(peers) else Action(kind="wait")
        barrier.wait()
        return Action(kind="send", target="hub", content=f"{agent.id} ok")

    world = star()
    assert world.run(decide, goal="hub") == "done"
    assert not [e for e in world.events if e[1] == "error"]


def test_events_stay_in_agent_order_whatever_finishes_first():
    import time

    def decide(agent, messages, peers):
        if agent.id == "hub":
            if messages[-1].sender == "user":
                return [Action(kind="send", target=p, content="report") for p in sorted(peers)]
            return Action(kind="finish", content="done")
        time.sleep({"a": 0.06, "b": 0.03, "c": 0.0}[agent.id])  # c answers first, a last
        return Action(kind="send", target="hub", content=f"{agent.id} ok")

    world = star()
    world.run(decide, goal="hub")

    tick2_sends = [e[1] for e in world.events if e[0] == 2 and e[2] == "send"]
    assert tick2_sends == ["a", "b", "c"]
    assert [m.sender for m in world.agents["hub"].history if m.sender != "hub"][-3:] == ["a", "b", "c"]
