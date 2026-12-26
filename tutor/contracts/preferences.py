from pydantic import BaseModel, ConfigDict

from tutor.domain.age_group import AgeGroup


class PreferencesPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age_group: AgeGroup


class SettingChangeItem(BaseModel):
    at: str
    what: str
    before: str | None = None
    after: str | None = None


class SettingsHistoryResponse(BaseModel):
    # Newest first.
    items: list[SettingChangeItem]
