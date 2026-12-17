from typing import List, Optional

from pydantic import BaseModel, Field


# ---- labelling -------------------------------------------------------------


class LabelRequest(BaseModel):
    filename: str
    timestep: int = Field(ge=0)
    success: bool
    penalty: float = -50.0


class InterventionRequest(BaseModel):
    filename: str
    timestep: int = Field(ge=0)


class ActionUpdateRequest(BaseModel):
    filename: str
    timestep: int = Field(ge=0)
    action: List[float]


class FilenameRequest(BaseModel):
    filename: str


class TaskAssignRequest(BaseModel):
    filename: str
    task_id: str


# ---- advantage pipeline ----------------------------------------------------


class AdvantageCalcRequest(BaseModel):
    filename: str
    gamma: float = Field(default=0.99, ge=0.0, le=1.0)
    lam: float = Field(default=0.95, ge=0.0, le=1.0)


class InvalidateRequest(BaseModel):
    filename: str
    cutoff: float = 0.0


# ---- recap workflow --------------------------------------------------------


class RecapTaskRequest(BaseModel):
    task_name: str


class RecapIterRequest(BaseModel):
    task_name: str
    iter_id: int = Field(default=0, ge=0)


class LoadDataRequest(BaseModel):
    task_name: Optional[str] = None
    iter_id: Optional[int] = Field(default=None, ge=0)
    data_id: Optional[str] = None
    is_pretrained: bool = False


# ---- training --------------------------------------------------------------


class ValueTrainRequest(BaseModel):
    config: str = "small"


class PolicyTrainRequest(BaseModel):
    config: str = "mock"
