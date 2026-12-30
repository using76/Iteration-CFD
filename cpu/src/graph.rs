// meteor-cfd - Copyright (c) 2026 주식회사 이터레이션즈 (Iterations Co., Ltd.)
// Source-available, not Open Source. Teaching and academic research are
// free; commercial and non-academic research require a licence.
// Enquiries: simul@msimul.com
// See LICENSE at the repository root.
// Provenance: see PROVENANCE.md. No GPL-licensed source was consulted.

//! A recorded graph: the list of its launches. A conditional node of the kind
//! WHILE is a loop over its own list as long as the number at its handle, which
//! kernels write (`cudaGraphSetConditional` in the shim), is not 0.

use crate::kernels::Launch;

pub enum Node {
    Launch(Launch),
    While(*const u32, Box<Graph>),
}
#[derive(Default)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// The numbers of the conditions; the outermost graph has them all.
    #[allow(clippy::vec_box)] // the program holds their addresses
    pub conditions: Vec<Box<u32>>,
    /// Where the one body of a conditional node is, for the program to read.
    #[allow(clippy::vec_box)]
    pub bodies: Vec<Box<*mut Graph>>,
}

impl Graph {
    pub fn run(&self) {
        for n in &self.nodes {
            match n {
                Node::Launch(l) => l.run(),
                Node::While(on, body) => {
                    // SAFETY: the handle lives as long as the graph; kernels write
                    // it, and those of this loop have returned.
                    while unsafe { on.read_volatile() } != 0 {
                        body.run();
                    }
                }
            }
        }
    }

    /// What is launched: the nodes as they are now.
    pub fn frozen(&self) -> Self {
        let copy = |n: &Node| match n {
            Node::Launch(l) => Node::Launch(l.clone()),
            Node::While(on, body) => Node::While(*on, Box::new(body.frozen())),
        };
        Self { nodes: self.nodes.iter().map(copy).collect(), ..Self::default() }
    }
}
