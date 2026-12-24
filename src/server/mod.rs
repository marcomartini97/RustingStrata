//! `rustingstrata serve` as seen from outside: HTTP, the chat page with its chats, MCP servers and the command sandbox.
//! `engine::serve` answers the requests.
pub mod chats;
pub mod http;
pub mod mcp;
pub mod sandbox;
