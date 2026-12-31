
from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


class MachineInput(BaseModel):
    """Operating conditions supplied for a machine."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "Type": "M",
                "Air temperature [K]": 300.0,
                "Process temperature [K]": 310.0,
                "Rotational speed [rpm]": 1500,
                "Torque [Nm]": 40.0,
                "Tool wear [min]": 120,
            }
        }
    )

    machine_type: Literal["L", "M", "H"] = Field(
        ...,
        alias="Type",
        description="Machine quality type: L, M, or H",
    )

    air_temperature: float = Field(
        ...,
        alias="Air temperature [K]",
        ge=250,
        le=350,
        description="Air temperature in Kelvin",
    )

    process_temperature: float = Field(
        ...,
        alias="Process temperature [K]",
        ge=250,
        le=400,
        description="Process temperature in Kelvin",
    )

    rotational_speed: int = Field(
        ...,
        alias="Rotational speed [rpm]",
        gt=0,
        le=10000,
        description="Rotational speed in revolutions per minute",
    )

    torque: float = Field(
        ...,
        alias="Torque [Nm]",
        ge=0,
        le=500,
        description="Torque in Newton-metres",
    )

    tool_wear: int = Field(
        ...,
        alias="Tool wear [min]",
        ge=0,
        le=1000,
        description="Accumulated tool wear in minutes",
    )


class FeatureExplanation(BaseModel):
    """Contribution of one feature to the model output."""

    feature: str
    value: float | str
    shap_value: float
    direction: Literal["increases_failure_score", "decreases_failure_score"]


class PredictionResponse(BaseModel):
    """Prediction returned by the API."""

    failure_probability: float
    threshold: float
    prediction: Literal["Failure risk", "No failure predicted"]
    risk_category: Literal["Low", "Medium", "High"]
    explanations: list[FeatureExplanation]
    message: str
