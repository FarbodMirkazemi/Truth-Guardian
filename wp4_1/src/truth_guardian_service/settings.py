import os
from urllib.parse import urlsplit
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator

class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid')
    root: Path = Path(__file__).resolve().parents[3]
    device: str = 'cpu'
    queue_capacity: int = Field(default=2, ge=1, le=8)
    timeout_seconds: float = Field(default=120, ge=.05, le=1800)
    max_body_bytes: int = Field(default=524288, ge=1024, le=2097152)
    max_input_chars: int = Field(default=20000, ge=100, le=500000)
    cors_origins: list[str] = []

    @field_validator('device')
    @classmethod
    def device_supported(cls, value):
        if value not in ('cpu', 'cuda', 'auto'):
            raise ValueError('device must be cpu, cuda or auto')
        return value

    @field_validator('cors_origins')
    @classmethod
    def explicit_origins(cls, value):
        if '*' in value:
            raise ValueError('Explicit local origins required')
        for origin in value:
            try:
                parsed = urlsplit(origin)
                valid = (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1')
                         and parsed.port is not None and not parsed.username and not parsed.password
                         and not parsed.path and not parsed.query and not parsed.fragment)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError('Only explicit loopback development origins are supported')
        return value

    @classmethod
    def environment(cls):
        fields = {}
        for key in ('root', 'device', 'queue_capacity', 'timeout_seconds', 'max_body_bytes', 'max_input_chars'):
            if 'TG_' + key.upper() in os.environ:
                fields[key] = os.environ['TG_' + key.upper()]
        fields['cors_origins'] = [x for x in os.environ.get('TG_CORS_ORIGINS', '').split(',') if x]
        return cls(**fields)
