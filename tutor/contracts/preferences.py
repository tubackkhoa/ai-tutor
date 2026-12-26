from pydantic import BaseModel, ConfigDict

from tutor.domain.age_group import AgeGroup


class PreferencesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age_group: AgeGroup
