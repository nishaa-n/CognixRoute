from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

FAULTS = ("verification_failure", "http_429", "timeout", "advanced_unavailable", "verifier_unavailable", "invalid_tool_args")


class Budget(BaseModel):
    memory_mb: int | None = Field(None,ge=128,le=32768,description="Optional local model memory cap; conservative preflight estimate")
    model_calls: int = Field(6, ge=0, le=20, description="Maximum provider attempts, retries included")
    tool_calls: int = Field(12, ge=0, le=40)
    escalations: int = Field(2, ge=0, le=4)
    seconds: float = Field(60, ge=1, le=300)
    output_tokens: int = Field(1536, ge=32, le=8192)
    input_tokens: int = Field(60000, ge=256, le=500000)
    max_cost: float | None = Field(None, ge=0, le=100, description="USD; None = no user-specified cap")


class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str = Field(default="", max_length=16000)


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=16000)
    conversation_id: str | None = Field(None, max_length=64)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=40)
    mode: Literal["live", "sandbox"] = "live"
    experimental_reference_ids: list[str] = Field(default_factory=list,max_length=8)
    routing_mode: Literal["production","experimental"] = "production"
    provider_mode: Literal["HYBRID_FREE","LOCAL_ONLY","GEMINI_ONLY"] = "HYBRID_FREE"
    profile: Literal["auto", "economy", "speed", "accuracy", "custom"] = "auto"
    budget: Budget = Field(default_factory=Budget)
    document_ids: list[str] = Field(default_factory=list, max_length=8)
    attachment_ids: list[str] = Field(default_factory=list, max_length=4)
    threshold: float = Field(0.95, ge=0.1, le=0.99)
    fault: str | bool | None = None
    baseline: str | bool = False
    candidate: str | None = None
    client_request_id: str | None = Field(None, max_length=64)
    weights: dict[str, float] = Field(default_factory=lambda: {"quality": 0.55, "cost": 0.15, "latency": 0.15, "risk": 0.15})

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v):
        if not v.strip():
            raise ValueError("Prompt is empty")
        return v

    @model_validator(mode="after")
    def valid(self):
        if self.experimental_reference_ids and self.routing_mode!="experimental":
            raise ValueError("Experimental references require explicit experimental routing mode")
        w = dict(self.weights)
        w.setdefault("risk", 0.0)
        if set(w) - {"quality", "cost", "latency", "risk"} or any(not 0 <= v <= 1 for v in w.values()) or sum(w.values()) <= 0:
            raise ValueError("Weights must be quality/cost/latency/risk values in [0,1] with a positive total")
        self.weights = w
        if self.fault is True:
            self.fault = "verification_failure"
        if self.fault is False:
            self.fault = None
        if self.fault:
            if self.mode != "sandbox":
                raise ValueError("Fault injection is sandbox-only")
            if self.fault not in FAULTS:
                raise ValueError("Unknown fault; choose one of " + ", ".join(FAULTS))
        return self


class Node(BaseModel):
    id: str
    component: str
    operation: str
    dependencies: list[str] = Field(default_factory=list)
    kind: str = "internal"  # model | tool | internal
    provider: str | None = None
    model: str | None = None
    params: dict = Field(default_factory=dict)
    status: str = "pending"
    timeout: float = 45
    retries: int = 0
    attempts: int = 0
    max_tokens: int = 1024
    expected_cost: float | None = None
    duration_ms: float = 0
    usage: dict = Field(default_factory=dict)
    cost: float | None = None
    input: object = None
    output: object = None
    error: str | None = None
    failure_category: str | None = None


class Plan(BaseModel):
    id: str
    family: str = ""
    nodes: list[Node]
    score: float
    predicted_latency_ms: float
    expected_quality: float
    expected_cost: float | None = None
    cost_status: str = ""
    reliability: float | None = None
    model_calls: int = 0
    tool_calls: int = 0
    rationale: str
    rejections: list[str] = Field(default_factory=list)
    not_selected_reason: str | None = None
    independent_verifier: bool | None = None
    learned_performance: dict | None = None

    @model_validator(mode="after")
    def dag(self):
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate node IDs")
        done = set()
        while len(done) < len(ids):
            ready = [n for n in self.nodes if n.id not in done and set(n.dependencies) <= done]
            if not ready:
                raise ValueError("Cycle or unknown dependency")
            done.update(n.id for n in ready)
        return self
