"""tspc —— 一颗 Groq 式数据流芯片(TSP)的软件模型 + 基于 MLIR(xDSL)的编译器。"""
from .driver import Compiled, compile_mlir, random_inputs, reference, run
from .target import Target

__all__ = ["Target", "Compiled", "compile_mlir", "run", "reference", "random_inputs"]
