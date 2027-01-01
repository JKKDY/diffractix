from __future__ import annotations

from collections.abc import Mapping, Sequence, Hashable
from dataclasses import dataclass
from functools import cached_property

from typing import Any

import numpy as np

from .ops import Op, get_op_functions



@dataclass(frozen=True)
class Input:
    index: int

@dataclass(frozen=True)
class Register:
    index: int

@dataclass(frozen=True)
class Constant:
    value: int | float | complex | np.ndarray

    def __post_init__(self):
        if isinstance(self.value, np.ndarray):
            value = np.array(self.value, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, "value", value)

Operand = Input | Register | Constant

@dataclass(frozen=True)
class UnaryInstruction:
    op: Op
    dst: int
    src: Operand


@dataclass(frozen=True)
class BinaryInstruction:
    op: Op
    dst: int
    left: Operand
    right: Operand

Instruction = UnaryInstruction | BinaryInstruction


@dataclass(frozen=True)
class Program:
    """
    Compiled numerical program for evaluating expression graphs.

    Inputs contain numerical variables followed by runtime symbols.
    Instructions produce a tuple of outputs, each of which may be a scalar
    or an array. Array constants are stored as owned, read-only copies.
    """
    # TODO rename to parameters
    parameter_indices: dict[int, int]       # id(Parameter) -> theta index
    runtime_symbols: dict[Hashable, int]     # symbol key -> symbol index

    _instructions: tuple[Instruction, ...]
    _outputs: tuple[Operand, ...]
    _register_count: int
        


    def evaluate(self, theta: Sequence, bindings: Mapping = {}) -> tuple:
        """
        Execute the program with the given inputs.

        Parameters
        ----------
        theta:
            numerical variable values in the compiled parameter order.
        bindings:
            Mapping of runtime symbol keys to their values, for example
            {"wavelength": 1064e-9, "temperature": 293.15}.

        Returns
        -------
        tuple
            Computed outputs in their compiled order.
        """
        # TODO: this should maybe be removed because our program may only access a subset of actual theta parameters 
        if np.ndim(theta) != 1:
            raise ValueError(
                f"Expected a one-dimensional array of {len(self.parameter_indices)} variable values, "
                f"got shape {np.shape(theta)}."
            )
        if len(theta) != len(self.parameter_indices):
            raise ValueError(
                f"Expected {len(self.parameter_indices)} variable values, got {len(theta)}."
            )
        
        sorted_symbols = sorted(self.runtime_symbols.items(), key=lambda item: item[1])
        steps, constants, outputs = self._plan
        functions = get_op_functions()
        values = [*theta, *(bindings[key] for key, _ in sorted_symbols), *constants]
        values += [None] * self._register_count
        for op, at, left, right in steps:
            values[at] = functions[op](values[left]) if right is None else functions[op](values[left], values[right])
        return tuple([values[at] for at in outputs])

    @cached_property
    def _plan(self) -> tuple[tuple, tuple, tuple]:
        """The instructions with places in one list instead of operands: the inputs, then the constants, then the registers."""
        input_count = len(self.parameter_indices) + len(self.runtime_symbols)
        constants: list[Any] = []
        places: dict[int, int] = {}

        operands = []
        for instruction in self._instructions:
            if isinstance(instruction, UnaryInstruction):
                operands.append((instruction.src,))
            elif isinstance(instruction, BinaryInstruction):
                operands.append((instruction.left, instruction.right))
            else:
                raise TypeError(f"Unknown instruction: {type(instruction).__name__}")
        for operand in (*(one for group in operands for one in group), *self._outputs):
            if isinstance(operand, Constant) and id(operand) not in places:
                places[id(operand)] = input_count + len(constants)
                constants.append(operand.value)
        first_register = input_count + len(constants)

        def place(operand: Operand) -> int:
            if isinstance(operand, Input):
                return operand.index
            if isinstance(operand, Register):
                return first_register + operand.index
            if isinstance(operand, Constant):
                return places[id(operand)]
            raise TypeError(f"Unknown operand: {type(operand).__name__}")

        steps = tuple(
            (instruction.op, first_register + instruction.dst, place(group[0]), place(group[1]) if len(group) > 1 else None)
            for instruction, group in zip(self._instructions, operands, strict=True)
        )
        return steps, tuple(constants), tuple(place(operand) for operand in self._outputs)


    def __str__(self) -> str:
        def format_operand(operand):
            if isinstance(operand, Register):
                return f"r{operand.index}"
            if isinstance(operand, Input):
                return f"i{operand.index}"
            if isinstance(operand, Constant):
                return repr(operand.value)
            raise TypeError(f"Unknown operand: {type(operand).__name__}")

        lines = ["INPUTS"]
        sorted_variables = sorted(self.parameter_indices.items(), key=lambda item: item[1])
        sorted_symbols = sorted(self.runtime_symbols.items(), key=lambda item: item[1])

        for parameter_id, index in sorted_variables:
            lines.append(f"  i{index}\ttheta[{index}]\t# Parameter id {parameter_id}")

        for key, index in sorted_symbols:
            lines.append(f"  i{len(self.parameter_indices) + index}\tsymbol[{key!r}]")

        lines.extend((
                f"\nREGISTERS  {self._register_count}",
                "\nPROGRAM",
            ))

        for instruction in self._instructions:
            if isinstance(instruction, UnaryInstruction):
                args = f"r{instruction.dst}, {format_operand(instruction.src)}"
            elif isinstance(instruction, BinaryInstruction):
                args = (
                    f"r{instruction.dst}, "
                    f"{format_operand(instruction.left)}, "
                    f"{format_operand(instruction.right)}"
                )
            else:
                raise TypeError(f"Unknown instruction: {type(instruction).__name__}")

            lines.append(f"  {instruction.op.name:<6} {args}")

        lines.append("\nOUTPUTS")
        for index, operand in enumerate(self._outputs):
            lines.append(f"  [{index}]\t{format_operand(operand)}")

        return "\n".join(lines)
