"""Signed-in personal owners' Matrix device controls for Chat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from mindroom.api import config_lifecycle
from mindroom.api.connection_agents import CONNECTIONS_HEADERS
from mindroom.api.connections_api_session import require_connections_api_mutation, require_connections_api_user
from mindroom.api.connections_session import SignInRoute
from mindroom.matrix.owner_device_keys import MAX_KEY_FILE_BYTES
from mindroom.matrix.owner_devices import OwnerDeviceError, OwnerDeviceStatus, get_owner_devices

if TYPE_CHECKING:
    from mindroom.matrix.owner_devices import OwnerDevices

__all__ = ["get_device", "import_keys", "router", "turn_off", "turn_on"]


class _DeviceRoute(SignInRoute):
    validation_status = 422
    validation_detail = "Invalid Matrix device request."


router = APIRouter(
    prefix="/api/connections/agents/{agent}/matrix-device",
    tags=["connections"],
    route_class=_DeviceRoute,
)


class _KeyImport(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    key_file: SecretStr = Field(min_length=1, max_length=MAX_KEY_FILE_BYTES)
    passphrase: SecretStr = Field(max_length=1024)


@dataclass(frozen=True, slots=True)
class _DeviceOwner:
    devices: OwnerDevices
    agent: str
    owner: str


async def _require_owner(agent: str, request: Request, response: Response) -> _DeviceOwner:
    response.headers.update(CONNECTIONS_HEADERS)
    user = await require_connections_api_user(request)
    snapshot = config_lifecycle.bind_current_request_snapshot(request)
    devices = get_owner_devices(snapshot.runtime_paths)
    if devices is None:
        raise HTTPException(503, "Matrix device service is not running.", headers=CONNECTIONS_HEADERS)
    if not devices.owns(agent, user.matrix_user_id):
        raise HTTPException(
            403,
            "Only the personal agent's owner can manage its Matrix device.",
            headers=CONNECTIONS_HEADERS,
        )
    return _DeviceOwner(devices, agent, user.matrix_user_id)


_Owner = Annotated[_DeviceOwner, Depends(_require_owner)]


@router.get("")
async def get_device(target: _Owner) -> OwnerDeviceStatus:
    """Read eligibility and the device fingerprint, never the access token."""
    return target.devices.status(target.agent)


@router.post("")
async def turn_on(request: Request, target: _Owner) -> OwnerDeviceStatus:
    """Enable one owner device and publish its verification fingerprint."""
    require_connections_api_mutation(request)
    try:
        return await target.devices.turn_on(target.agent, target.owner)
    except OwnerDeviceError as exc:
        raise HTTPException(409, str(exc), headers=CONNECTIONS_HEADERS) from None
    except OSError:
        raise HTTPException(503, "Cannot save the Matrix device.", headers=CONNECTIONS_HEADERS) from None


@router.delete("")
async def turn_off(request: Request, target: _Owner) -> OwnerDeviceStatus:
    """Remove the local encryption keys and sign the device out."""
    require_connections_api_mutation(request)
    try:
        return await target.devices.turn_off(target.agent, target.owner)
    except OwnerDeviceError as exc:
        raise HTTPException(403, str(exc), headers=CONNECTIONS_HEADERS) from None
    except OSError:
        raise HTTPException(503, "Cannot remove the Matrix device store.", headers=CONNECTIONS_HEADERS) from None


@router.post("/keys")
async def import_keys(body: _KeyImport, request: Request, target: _Owner) -> dict[str, int]:
    """Import a Matrix session export for this owner and return only the newly stored count."""
    require_connections_api_mutation(request)
    try:
        imported = await target.devices.import_keys(
            target.agent,
            target.owner,
            body.key_file.get_secret_value(),
            body.passphrase.get_secret_value(),
        )
    except OwnerDeviceError as exc:
        raise HTTPException(400, str(exc), headers=CONNECTIONS_HEADERS) from None
    return {"imported": imported}
