//! A swarm definition: who the agents are, who may message whom, and what to ask.
//! Plain data, validated on creation, so a bad definition fails before it runs.

use serde::{Deserialize, Serialize};

use crate::world::{Agent, Message, World};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AgentSpec {
    pub id: String,
    /// Short display label, e.g. "school counselor".
    pub title: String,
    /// Responsibilities, priors, who it reports to, when it is done.
    pub role: String,
    /// Only what this agent knows at the start.
    pub context: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    pub description: String,
    pub agents: Vec<AgentSpec>,
    pub edges: Vec<(String, String)>,
    pub goal: String,
    pub prompt: String,
}

fn valid_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars.next().is_some_and(|c| c.is_ascii_lowercase())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-')
        && id.len() <= 24
}

impl Project {
    /// Check the definition; the error says what to fix, for the planner's retry.
    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() || self.prompt.trim().is_empty() {
            return Err("name and prompt must not be empty".into());
        }
        if !(2..=8).contains(&self.agents.len()) {
            return Err(format!("need 2 to 8 agents, got {}", self.agents.len()));
        }
        for (i, a) in self.agents.iter().enumerate() {
            if self.agents[..i].iter().any(|b| b.id == a.id) {
                return Err(format!("duplicate agent id {:?}", a.id));
            }
            if !valid_id(&a.id) {
                return Err(format!("agent id {:?} must be lowercase letters, digits, _ or -, at most 24", a.id));
            }
            if ["user", "system"].contains(&a.id.as_str()) {
                return Err(format!("agent id {:?} is reserved; use another name", a.id));
            }
            if a.role.trim().is_empty() || a.context.trim().is_empty() {
                return Err(format!("agent {:?} needs a role and a context", a.id));
            }
        }
        if !self.agents.iter().any(|a| a.id == self.goal) {
            return Err(format!("goal {:?} is not an agent", self.goal));
        }
        if self.edges.is_empty() {
            return Err("at least one edge is required".into());
        }
        self.build_world().map(|_| ())
    }

    /// A fresh world with the prompt waiting in the goal agent's inbox.
    pub fn build_world(&self) -> Result<World, String> {
        let agents = self.agents.iter().map(|a| Agent::new(&a.id, &a.title, &a.role, &a.context)).collect();
        let mut world = World::new(agents, &self.edges)?;
        world.deliver(Message { sender: "user".into(), receiver: self.goal.clone(), content: self.prompt.clone() });
        Ok(world)
    }
}
