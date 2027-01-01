from collections.abc import Mapping, Sequence
import math
from numbers import Real

import numpy as np


from .node import (
    Node,
    Literal,
    Parameter,
    Symbol,
    InputNode,
    BinaryOp,
    UnaryOp
)

from .program import (
    Input, 
    Register, 
    Constant, 
    Operand,
    UnaryInstruction, 
    BinaryInstruction, 
    Program
)

from .errors import ASTCycleError, UnresolvedInputError, UnsupportedNodeError
from .graph_utils import describe_node

def compile_graph(roots: Sequence[Node], bindings: Mapping = {}) -> Program:
    """Compile expression graphs into an optimized executable program."""
    return optimize(precompile(roots, bindings))

def optimize(program: Program) -> Program:
    """Optimize the program and allocate registers."""
    program = _fold_constants_and_cse(program)
    program = _eliminate_dead_code(program)
    program = _allocate_registers(program)
    return program


def precompile(roots: Sequence[Node], bindings: Mapping = {}) -> Program:
    """Translate expression graphs into an unoptimized program."""
    parameter_indices: dict[int, int] = {}
    runtime_symbols: dict[object, int] = {}
    instructions: list[UnaryInstruction | BinaryInstruction] = []
    compiled: dict[int, Operand] = {}
    active: set[int] = set()

    for root in roots:
        if not isinstance(root, Node):
            raise TypeError(f"AST root must be a Node, got {type(root).__name__}.")
        if id(root) in compiled:
            continue

        stack: list[Node | None] = [root]
        while stack:
            node = stack.pop()
            if node is None:
                node = stack.pop()
                node_id = id(node)
                active.remove(node_id)
                if isinstance(node, BinaryOp):
                    dst = len(instructions)
                    instructions.append(
                        BinaryInstruction(node.op, dst, compiled[id(node.left)], compiled[id(node.right)])
                    )
                    compiled[node_id] = Register(dst)
                elif isinstance(node, UnaryOp):
                    dst = len(instructions)
                    instructions.append(UnaryInstruction(node.op, dst, compiled[id(node.operand)]))
                    compiled[node_id] = Register(dst)
                elif isinstance(node, InputNode):
                    compiled[node_id] = compiled[id(node.node)]
                else:
                    compiled[node_id] = compiled[id(bindings[node.key])]
                continue

            node_id = id(node)
            if node_id in active:
                raise ASTCycleError(f"Cycle detected at {describe_node(node)}.")
            if node_id in compiled:
                continue

            if isinstance(node, BinaryOp):
                active.add(node_id)
                stack.append(node)
                stack.append(None)
                stack.append(node.right)
                stack.append(node.left)
            elif isinstance(node, Literal):
                compiled[node_id] = Constant(node.value)
            elif isinstance(node, Parameter):
                node._validate_bounds(node.lower_bound, node.upper_bound)
                value = node.value
                if type(value) is not float and type(value) is not int:
                    if isinstance(value, bool) or not isinstance(value, Real):
                        raise TypeError(f"Parameter {node.full_name!r} must have a real scalar value.")
                if math.isnan(value) or not node.lower_bound <= value <= node.upper_bound:
                    raise ValueError(f"Parameter {node.full_name!r} has a value outside its bounds or NaN.")
                if node.is_variable:
                    index = len(parameter_indices)
                    parameter_indices[node_id] = index
                    compiled[node_id] = Input(index)
                else:
                    compiled[node_id] = Constant(value)
            elif isinstance(node, InputNode):
                if node.node is None:
                    raise UnresolvedInputError("Encountered an empty InputNode.")
                active.add(node_id)
                stack.append(node)
                stack.append(None)
                stack.append(node.node)
            elif isinstance(node, UnaryOp):
                active.add(node_id)
                stack.append(node)
                stack.append(None)
                stack.append(node.operand)
            elif isinstance(node, Symbol):
                key = node.key
                if key in bindings:
                    value = bindings[key]
                    if isinstance(value, Node):
                        active.add(node_id)
                        stack.append(node)
                        stack.append(None)
                        stack.append(value)
                    else:
                        compiled[node_id] = Constant(value)
                else:
                    sym_index = runtime_symbols.get(key)
                    if sym_index is None:
                        sym_index = len(runtime_symbols)
                        runtime_symbols[key] = sym_index
                    compiled[node_id] = Input(-1 - sym_index)
            else:
                raise UnsupportedNodeError(f"Unsupported AST node type: {type(node).__name__}")

    if runtime_symbols:
        parameter_count = len(parameter_indices)
        symbol_inputs = tuple(Input(parameter_count + i) for i in range(len(runtime_symbols)))

        def resolve_operand(operand: Operand) -> Operand:
            if isinstance(operand, Input) and operand.index < 0:
                return symbol_inputs[-1 - operand.index]
            return operand

        instructions = [
            UnaryInstruction(inst.op, inst.dst, resolve_operand(inst.src))
            if isinstance(inst, UnaryInstruction)
            else BinaryInstruction(inst.op, inst.dst, resolve_operand(inst.left), resolve_operand(inst.right))
            for inst in instructions
        ]
        outputs = tuple(resolve_operand(compiled[id(root)]) for root in roots)
    else:
        outputs = tuple(compiled[id(root)] for root in roots)

    return Program(
        parameter_indices=parameter_indices,
        runtime_symbols=runtime_symbols,
        _instructions=tuple(instructions),
        _outputs=outputs,
        _register_count=len(instructions),
    )
    



#----------------------------
# OPTIMIZATION IMPLEMENTATION
#----------------------------

def _replace_operand(operand, replacements):
    if isinstance(operand, Register):
        return replacements[operand.index]
    return operand

def _sources(instruction):
    """Return instruction operands in evaluation order."""
    if isinstance(instruction, UnaryInstruction):
        return (instruction.src,)
    if isinstance(instruction, BinaryInstruction):
        return instruction.left, instruction.right
    raise TypeError(f"Unknown instruction: {type(instruction).__name__}")

def _operand_key(operand: Operand):
    """Return a key for CSE, or None if the operand cannot be compared safely."""
    if isinstance(operand, (Input, Register)):
        return type(operand), operand.index

    value = operand.value
    value_type = type(value)

    if value_type is float:
        return (Constant, float, repr(value)) if math.isfinite(value) else None
    if value_type is int or value_type is bool:
        return Constant, value_type, repr(value)
    if value_type is complex:
        if math.isfinite(value.real) and math.isfinite(value.imag):
            return Constant, complex, repr(value)
        return None
    return None

def _rewrite_instruction(instruction, destination, operands):
    if isinstance(instruction, UnaryInstruction):
        return UnaryInstruction(instruction.op, destination, operands[0])
    return BinaryInstruction(instruction.op, destination, operands[0], operands[1])

def _fold_constants_and_cse(program: Program) -> Program:
    """Fold constant expressions and merge equivalent instructions."""
    instructions = []
    replacements = {}
    computations = {}

    for instruction in program._instructions:
        operands = tuple(
            _replace_operand(operand, replacements) for operand in _sources(instruction)
        )
        keys = tuple(_operand_key(operand) for operand in operands)
        comparable = all(key is not None for key in keys)

        # fold constants
        if comparable and all(isinstance(operand, Constant) for operand in operands):
            try:
                value = instruction.op.func(*(operand.value for operand in operands))
                if type(value) not in (bool, int, float, complex) and np.ndim(value) == 0:
                    # Backend functions return NumPy or JAX scalars; keys need Python numbers.
                    value = np.asarray(value).item()
                constant = Constant(value)

                if _operand_key(constant) is not None:
                    replacements[instruction.dst] = constant
                    continue

            except (ArithmeticError, TypeError, ValueError):
                # Leave operations that cannot be folded for runtime evaluation.
                pass
        
        # common subexpression elimination
        key = (type(instruction), instruction.op, keys)
        if comparable and key in computations:
            replacements[instruction.dst] = computations[key]
            continue

        destination = len(instructions)
        instructions.append(_rewrite_instruction(instruction, destination, operands))
        replacement = Register(destination)
        replacements[instruction.dst] = replacement
        if comparable:
            computations[key] = replacement

    outputs = tuple(_replace_operand(output, replacements) for output in program._outputs)
    return Program(
        parameter_indices=dict(program.parameter_indices),
        runtime_symbols=dict(program.runtime_symbols),
        _instructions=tuple(instructions),
        _outputs=outputs,
        _register_count=len(instructions),
    )


def _eliminate_dead_code(program: Program) -> Program:
    """Remove instructions that do not contribute to an output."""
    live = set()
    for output in program._outputs:
        if isinstance(output, Register):
            live.add(output.index)

    retained = []
    for instruction in reversed(program._instructions):
        if instruction.dst not in live:
            continue
        retained.append(instruction)
        for operand in _sources(instruction):
            if isinstance(operand, Register):
                live.add(operand.index)

    instructions = []
    replacements = {}
    for instruction in reversed(retained):
        operands = tuple(
            _replace_operand(operand, replacements)
            for operand in _sources(instruction)
        )
        destination = len(instructions)
        instructions.append(_rewrite_instruction(instruction, destination, operands))
        replacements[instruction.dst] = Register(destination)

    outputs = tuple(_replace_operand(output, replacements) for output in program._outputs)
    return Program(
        parameter_indices=dict(program.parameter_indices),
        runtime_symbols=dict(program.runtime_symbols),
        _instructions=tuple(instructions),
        _outputs=outputs,
        _register_count=len(instructions),
    )


def _allocate_registers(program: Program) -> Program:
    """Reuse registers after their final use."""
    last_use = {}
    for index, instruction in enumerate(program._instructions):
        for operand in _sources(instruction):
            if isinstance(operand, Register):
                last_use[operand.index] = index

    for output in program._outputs:
        if isinstance(output, Register):
            last_use[output.index] = len(program._instructions)

    instructions = []
    replacements = {}
    available = []
    register_count = 0

    for index, instruction in enumerate(program._instructions):
        sources = _sources(instruction)
        operands = tuple(_replace_operand(source, replacements) for source in sources)

        released = set()
        for source in sources:
            if not isinstance(source, Register) or source.index in released:
                continue
            if last_use[source.index] == index:
                available.append(replacements[source.index].index)
                released.add(source.index)

        # Evaluation reads all sources before writing the destination.
        if available:
            destination = available.pop()
        else:
            destination = register_count
            register_count += 1

        instructions.append(_rewrite_instruction(instruction, destination, operands))
        replacements[instruction.dst] = Register(destination)
        if instruction.dst not in last_use:
            available.append(destination)

    outputs = tuple(_replace_operand(output, replacements) for output in program._outputs)
    return Program(
        parameter_indices=dict(program.parameter_indices),
        runtime_symbols=dict(program.runtime_symbols),
        _instructions=tuple(instructions),
        _outputs=outputs,
        _register_count=register_count,
    )
