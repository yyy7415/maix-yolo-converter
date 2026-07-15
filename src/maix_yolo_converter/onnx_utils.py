from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: list[str | int]
    dtype: str

    @property
    def shape_text(self) -> str:
        return "[" + ",".join(str(x) for x in self.shape) + "]"


@dataclass(frozen=True)
class NodeInfo:
    index: int
    name: str
    op_type: str
    inputs: list[str]
    outputs: list[str]
    domain: str = ""
    attributes: dict[str, str] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return self.name or f"{self.op_type}_{self.index}"

    @property
    def search_text(self) -> str:
        parts = [self.name, self.op_type, self.domain, *self.inputs, *self.outputs]
        return " ".join(p for p in parts if p).lower()


@dataclass(frozen=True)
class OnnxInfo:
    path: Path
    inputs: list[TensorInfo]
    outputs: list[TensorInfo]
    candidate_output_names: list[str]
    nodes: list[NodeInfo] = field(default_factory=list)
    producer_name: str = ""
    opset_imports: list[str] = field(default_factory=list)

    @property
    def primary_input(self) -> TensorInfo | None:
        return self.inputs[0] if self.inputs else None

    @property
    def op_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node in self.nodes:
            counts[node.op_type] = counts.get(node.op_type, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _dim_to_value(dim: Any) -> str | int:
    if dim.dim_value:
        return int(dim.dim_value)
    if dim.dim_param:
        return str(dim.dim_param)
    return "?"


def _tensor_info(value_info: Any) -> TensorInfo:
    tensor_type = value_info.type.tensor_type
    elem_type = tensor_type.elem_type
    dtype = TensorProto.DataType.Name(elem_type) if elem_type else "UNKNOWN"
    shape = [_dim_to_value(dim) for dim in tensor_type.shape.dim]
    return TensorInfo(name=value_info.name, shape=shape, dtype=dtype)


def _attribute_to_text(attr: Any) -> str:
    attr_type = onnx.AttributeProto.AttributeType.Name(attr.type)
    try:
        if attr.type == onnx.AttributeProto.INT:
            return str(attr.i)
        if attr.type == onnx.AttributeProto.FLOAT:
            return str(attr.f)
        if attr.type == onnx.AttributeProto.STRING:
            return attr.s.decode("utf-8", errors="replace")
        if attr.type == onnx.AttributeProto.INTS:
            return ",".join(str(x) for x in attr.ints)
        if attr.type == onnx.AttributeProto.FLOATS:
            return ",".join(str(x) for x in attr.floats)
        if attr.type == onnx.AttributeProto.STRINGS:
            return ",".join(x.decode("utf-8", errors="replace") for x in attr.strings)
        if attr.type == onnx.AttributeProto.TENSOR:
            return f"Tensor({attr.t.name}, dims={list(attr.t.dims)})"
        if attr.type == onnx.AttributeProto.GRAPH:
            return f"Graph({attr.g.name})"
    except Exception as exc:
        return f"<{attr_type}: {exc}>"
    return f"<{attr_type}>"


def _node_info(index: int, node: Any) -> NodeInfo:
    attrs = {attr.name: _attribute_to_text(attr) for attr in node.attribute}
    return NodeInfo(
        index=index,
        name=node.name,
        op_type=node.op_type,
        inputs=[x for x in node.input if x],
        outputs=[x for x in node.output if x],
        domain=node.domain,
        attributes=attrs,
    )


def parse_onnx(path: str | Path) -> OnnxInfo:
    p = Path(path)
    model = onnx.load(str(p))
    graph = model.graph
    initializer_names = {init.name for init in graph.initializer}
    inputs = [_tensor_info(i) for i in graph.input if i.name not in initializer_names]
    outputs = [_tensor_info(o) for o in graph.output]
    nodes = [_node_info(idx, node) for idx, node in enumerate(graph.node)]
    candidate_names = [o.name for o in outputs]
    if not candidate_names:
        produced = {out for node in graph.node for out in node.output if out}
        consumed = {inp for node in graph.node for inp in node.input if inp}
        candidate_names = sorted(produced - consumed)
    opsets = [f"{op.domain or 'ai.onnx'}:{op.version}" for op in model.opset_import]
    return OnnxInfo(
        path=p,
        inputs=inputs,
        outputs=outputs,
        candidate_output_names=candidate_names,
        nodes=nodes,
        producer_name=model.producer_name,
        opset_imports=opsets,
    )


def filter_nodes(nodes: list[NodeInfo], query: str) -> list[NodeInfo]:
    q = query.strip().lower()
    if not q:
        return nodes
    terms = [term for term in q.split() if term]
    return [node for node in nodes if all(term in node.search_text for term in terms)]


def infer_input_hw(info: OnnxInfo, fallback_w: int, fallback_h: int) -> tuple[int, int]:
    inp = info.primary_input
    if not inp or len(inp.shape) < 4:
        return fallback_w, fallback_h
    shape = inp.shape
    try:
        if shape[1] == 3:
            return int(shape[3]), int(shape[2])
        if shape[3] == 3:
            return int(shape[2]), int(shape[1])
    except Exception:
        pass
    return fallback_w, fallback_h
