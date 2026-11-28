#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
#![allow(clippy::type_complexity)]

pub mod candidate;
pub mod shape;
