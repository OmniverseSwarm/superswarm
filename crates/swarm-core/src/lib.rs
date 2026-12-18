//! SuperSwarm's engine: the tick-based world, swarm definitions, the grammars that constrain the
//! model, and the controller that runs a swarm against any [`controller::Model`].

pub mod controller;
pub mod grammar;
pub mod project;
pub mod transcript;
pub mod world;

pub use controller::{Controller, Entry, Model, Mood, RunView, Sentiment, Status, TickSummary};
pub use project::{AgentSpec, Project};
pub use world::{Action, Agent, Event, EventKind, Message, Turn, World};
