// SPDX-License-Identifier: Apache-2.0
//! Native Vulkan trainer for DFlash-2 drafters: Annul's serving graph, exact gradients for
//! both LoRA adaptation and full-weight from-scratch training (`--train-full`), optional compact
//! `d2t` hot-vocabulary LM head slicing, and tree-replay evaluation.

pub mod cli;
pub mod data;
pub mod model;
pub mod rt;
#[cfg(test)]
mod tests;
pub mod tree;

pub use cli::{
    run_dflash2_eval_cli, run_dflash2_merge_cli, run_dflash2_sit_cli, Dflash2EvalCli,
    Dflash2MergeCli, Dflash2SitCli,
};
