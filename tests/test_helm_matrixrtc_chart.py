"""Rendered Helm manifest checks for the optional MatrixRTC chart."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.test_helm_instance_worker_isolation import (
    _container,
    _env_by_name,
    _init_container,
    _render_chart,
    _resource,
    _run_helm_template,
)

CHART = Path("cluster/k8s/matrixrtc")
REQUIRED = (
    "keys.existingSecret=matrixrtc-keys",
    "livekit.media.loadBalancerIP=203.0.113.10",
    "auth.livekitUrl=wss://matrix.example.com/livekit/sfu",
    "auth.hsServerName=example.com",
    "auth.appserviceRegistration.existingSecret=matrixrtc-appservice",
)
LIVEKIT = "matrixrtc-mindroom-matrixrtc-livekit"
AUTH = "matrixrtc-mindroom-matrixrtc-auth"
REGISTRATION_PATH = "/etc/matrixrtc/appservice/registration.yaml"
HTTP_PROBE = {"path": "/healthz", "port": "http"}
ISSUER_HEALTHCHECK = {"command": ["/lk-jwt-service-healthcheck"]}


def _render(*set_args: str) -> list[dict[str, Any]]:
    return _render_chart(CHART, *REQUIRED, *set_args, release_name="matrixrtc")


def _livekit_config(docs: list[dict[str, Any]]) -> dict[str, Any]:
    return yaml.safe_load(_resource(docs, "ConfigMap", LIVEKIT)["data"]["config.yaml"])


def test_media_address_feeds_both_the_load_balancer_and_livekit_advertisement() -> None:
    """Clients only reach media when LiveKit advertises the address and ports the load balancer serves."""
    docs = _render()
    config = _livekit_config(docs)
    media = _resource(docs, "Service", f"{LIVEKIT}-media")

    assert config["rtc"] == {"node_ip": "203.0.113.10", "tcp_port": 7881, "udp_port": 7882, "use_external_ip": False}
    assert config["room"] == {"auto_create": False}
    assert media["spec"]["type"] == "LoadBalancer"
    assert media["spec"]["loadBalancerIP"] == "203.0.113.10"
    assert [(port["protocol"], port["port"]) for port in media["spec"]["ports"]] == [("TCP", 7881), ("UDP", 7882)]


def test_both_components_share_one_secret_without_putting_keys_in_the_config() -> None:
    """LiveKit's key list is derived from the same Secret keys the authorization service reads."""
    docs = _render()
    livekit_env = _container(_resource(docs, "Deployment", LIVEKIT), "livekit")["env"]
    auth_env = _env_by_name(_container(_resource(docs, "Deployment", AUTH), "auth"))
    secret_ref = {"name": "matrixrtc-keys", "key": "LIVEKIT_KEY"}

    names = [entry["name"] for entry in livekit_env]
    assert names.index("MATRIXRTC_API_KEY") < names.index("LIVEKIT_KEYS")
    assert names.index("MATRIXRTC_API_SECRET") < names.index("LIVEKIT_KEYS")
    assert livekit_env[names.index("MATRIXRTC_API_KEY")]["valueFrom"]["secretKeyRef"] == secret_ref
    livekit_keys = livekit_env[names.index("LIVEKIT_KEYS")]["value"]
    assert livekit_keys == '"$(MATRIXRTC_API_KEY)": "$(MATRIXRTC_API_SECRET)"'
    # LiveKit keeps only string secrets, so a digits-only secret must not parse as a number.
    expanded = livekit_keys.replace("$(MATRIXRTC_API_KEY)", "12345678").replace("$(MATRIXRTC_API_SECRET)", "1" * 32)
    assert yaml.safe_load(expanded) == {"12345678": "1" * 32}
    assert auth_env["LIVEKIT_KEY"]["valueFrom"]["secretKeyRef"] == secret_ref
    assert auth_env["LIVEKIT_SECRET"]["valueFrom"]["secretKeyRef"] == {
        "name": "matrixrtc-keys",
        "key": "LIVEKIT_SECRET",
    }
    assert auth_env["LIVEKIT_URL"]["value"] == "wss://matrix.example.com/livekit/sfu"
    assert "keys" not in _livekit_config(docs)
    assert "key_file" not in _livekit_config(docs)


def test_federated_issuer_uses_the_appservice_and_serves_the_service_directly() -> None:
    """The upstream issuer checks membership on the local homeserver and keeps the existing HTTP Service."""
    docs = _render(
        "auth.extraEnv[0].name=LIVEKIT_CS_API_URL_OVERRIDES",
        "auth.extraEnv[0].value=example.com=https://matrix.example.com",
    )
    deployment = _resource(docs, "Deployment", AUTH)
    pod_spec = deployment["spec"]["template"]["spec"]
    (issuer,) = pod_spec["containers"]
    env = _env_by_name(issuer)

    assert deployment["spec"]["strategy"] == {"type": "Recreate", "rollingUpdate": None}
    assert pod_spec["terminationGracePeriodSeconds"] == 30
    assert "initContainers" not in pod_spec
    assert "restartPolicy" not in issuer
    assert issuer["image"] == "ghcr.io/element-hq/lk-jwt-service:0.11.0"
    assert env["LIVEKIT_HS_SERVER_NAME"]["value"] == "example.com"
    assert env["LIVEKIT_AS_REGISTRATION_FILE"]["value"] == REGISTRATION_PATH
    assert env["LIVEKIT_CAN_UPDATE_OWN_METADATA"]["value"] == "true"
    assert env["LIVEKIT_JWT_BIND"]["value"] == ":8080"
    assert env["LIVEKIT_CS_API_URL_OVERRIDES"]["value"] == "example.com=https://matrix.example.com"
    assert "LIVEKIT_FULL_ACCESS_HOMESERVERS" not in env
    assert issuer["volumeMounts"] == [
        {"name": "appservice-registration", "mountPath": "/etc/matrixrtc/appservice", "readOnly": True},
    ]
    assert pod_spec["volumes"] == [
        {
            "name": "appservice-registration",
            "secret": {
                "secretName": "matrixrtc-appservice",
                "items": [{"key": "registration.yaml", "path": "registration.yaml"}],
            },
        },
    ]
    assert issuer["ports"] == [{"name": "http", "containerPort": 8080, "protocol": "TCP"}]
    assert issuer["readinessProbe"]["httpGet"] == issuer["livenessProbe"]["httpGet"] == HTTP_PROBE
    assert _resource(docs, "Service", AUTH)["spec"]["ports"] == [
        {"name": "http", "port": 8080, "targetPort": "http", "protocol": "TCP"},
    ]


def test_local_only_issuer_runs_as_native_sidecar_to_the_gate() -> None:
    """The issuer starts first and shuts down last, while only the gate serves the HTTP port."""
    image = "registry.example.com/rtc/livekit-local-issuer:1.0.0"
    docs = _render(
        "auth.localOnly.enabled=true",
        f"auth.localOnly.image={image}",
        "auth.port=8090",
        "auth.appserviceRegistration.key=matrixrtc.yaml",
        "networkPolicy.enabled=true",
        "networkPolicy.clientPodSelector.matchLabels.app=client",
    )
    deployment = _resource(docs, "Deployment", AUTH)
    issuer = _init_container(deployment, "auth")
    pod_spec = deployment["spec"]["template"]["spec"]
    (gate,) = pod_spec["containers"]
    service_ports = _resource(docs, "Service", AUTH)["spec"]["ports"]

    assert pod_spec["terminationGracePeriodSeconds"] == 15
    assert issuer["restartPolicy"] == "Always"
    assert _env_by_name(issuer)["LIVEKIT_JWT_BIND"]["value"] == "127.0.0.1:8081"
    assert not {"ports", "readinessProbe"} & issuer.keys()
    assert issuer["startupProbe"]["exec"] == issuer["livenessProbe"]["exec"] == ISSUER_HEALTHCHECK
    assert pod_spec["volumes"][0]["secret"]["items"] == [{"key": "matrixrtc.yaml", "path": "registration.yaml"}]
    assert gate["name"] == "local-only"
    assert gate["image"] == image
    assert gate["args"] == ["--server-name", "example.com", "--port", "8090", "--issuer-port", "8081"]
    assert not {"volumeMounts", "env", "envFrom"} & gate.keys()
    assert gate["securityContext"] == issuer["securityContext"]
    assert gate["resources"]["requests"]
    assert gate["resources"]["limits"]
    assert gate["ports"] == [{"name": "http", "containerPort": 8090, "protocol": "TCP"}]
    assert gate["readinessProbe"]["httpGet"] == HTTP_PROBE
    assert gate["livenessProbe"]["tcpSocket"] == {"port": "http"}
    assert service_ports == [{"name": "http", "port": 8090, "targetPort": "http", "protocol": "TCP"}]
    assert _resource(docs, "NetworkPolicy", AUTH)["spec"]["ingress"][0]["ports"] == [{"protocol": "TCP", "port": 8090}]


@pytest.mark.parametrize(("set_args", "level"), [((), "warn"), (("auth.logLevel=debug",), "debug")])
def test_authorization_service_logs_at_the_configured_level(set_args: tuple[str, ...], level: str) -> None:
    """The service logs every health probe at info, on stderr, where log collectors read each line as an error."""
    auth_env = _env_by_name(_container(_resource(_render(*set_args), "Deployment", AUTH), "auth"))

    assert auth_env["LIVEKIT_LOG_LEVEL"] == {"name": "LIVEKIT_LOG_LEVEL", "value": level}


def test_pods_disable_service_links_that_livekit_would_parse_as_flags() -> None:
    """A Service named livekit injects LIVEKIT_PORT=tcp://..., which LiveKit rejects as its port flag."""
    docs = _render()

    for name in (LIVEKIT, AUTH):
        pod_spec = _resource(docs, "Deployment", name)["spec"]["template"]["spec"]
        assert pod_spec["enableServiceLinks"] is False
        assert pod_spec["automountServiceAccountToken"] is False
        assert pod_spec["securityContext"]["runAsNonRoot"] is True


def test_extra_livekit_config_merges_without_replacing_the_media_address() -> None:
    """Operators can add LiveKit options while the chart keeps owning the advertised media address."""
    docs = _render(
        "livekit.extraConfig.webhook.urls[0]=http://hooks.example.com",
        "livekit.extraConfig.rtc.allow_tcp_fallback=true",
    )
    config = _livekit_config(docs)

    assert config["webhook"] == {"urls": ["http://hooks.example.com"]}
    assert config["rtc"]["allow_tcp_fallback"] is True
    assert config["rtc"]["node_ip"] == "203.0.113.10"


def test_network_policy_admits_selected_proxies_and_open_media() -> None:
    """Only the public proxy reaches the HTTP ports, while media stays reachable from any client."""
    assert not [doc for doc in _render() if doc["kind"] == "NetworkPolicy"]

    docs = _render(
        "networkPolicy.enabled=true",
        "networkPolicy.clientPodSelector.matchLabels.app=client",
        "networkPolicy.extraFrom[0].namespaceSelector.matchLabels.team=ingress",
    )
    livekit_rules = _resource(docs, "NetworkPolicy", LIVEKIT)["spec"]["ingress"]
    auth_rules = _resource(docs, "NetworkPolicy", AUTH)["spec"]["ingress"]
    proxy_peers = [
        {"podSelector": {"matchLabels": {"app": "client"}}},
        {"namespaceSelector": {"matchLabels": {"team": "ingress"}}},
    ]

    assert livekit_rules[0]["from"] == proxy_peers
    assert livekit_rules[0]["ports"] == [{"protocol": "TCP", "port": 7880}]
    assert livekit_rules[1] == {"ports": [{"protocol": "TCP", "port": 7881}, {"protocol": "UDP", "port": 7882}]}
    assert auth_rules == [{"from": proxy_peers, "ports": [{"protocol": "TCP", "port": 8080}]}]


@pytest.mark.parametrize(
    ("dropped", "extra", "message"),
    [
        ("keys.existingSecret", (), "keys.existingSecret is required"),
        ("livekit.media.loadBalancerIP", (), "livekit.media.loadBalancerIP is required"),
        ("auth.livekitUrl", (), "auth.livekitUrl is required"),
        ("auth.hsServerName", (), "auth.hsServerName is required"),
        ("auth.appserviceRegistration.existingSecret", (), "auth.appserviceRegistration.existingSecret is required"),
        (None, ("auth.hsServerName=https://matrix.example.com",), "auth.hsServerName must be a Matrix server name"),
        (None, ("auth.appserviceRegistration.key=",), "auth.appserviceRegistration.key is required"),
        (None, ("auth.fullAccessHomeservers[0]=example.com",), "auth.fullAccessHomeservers was removed"),
        (None, ("auth.port=65536",), "auth.port must be an integer from 1 to 65535"),
        (None, ("auth.localOnly.enabled=true",), "auth.localOnly.image is required"),
        (
            None,
            ("auth.localOnly.enabled=true", "auth.localOnly.image=registry.example.com/rtc/livekit-local-issuer"),
            "auth.localOnly.image must include a tag or digest",
        ),
        (
            None,
            ("auth.localOnly.enabled=true", "auth.localOnly.image=example.com/gate:1.0.0", "auth.port=8081"),
            "auth.port must not be 8081 when auth.localOnly.enabled=true",
        ),
        (
            None,
            ("auth.extraEnv[0].name=LIVEKIT_JWT_BIND", "auth.extraEnv[0].value=:8081"),
            "auth.extraEnv must not set LIVEKIT_JWT_BIND",
        ),
        (
            None,
            ("auth.extraEnv[0].name=LIVEKIT_REQUIRE_ROOM_MEMBERSHIP", "auth.extraEnv[0].value=true"),
            "auth.extraEnv must not set LIVEKIT_REQUIRE_ROOM_MEMBERSHIP",
        ),
        *[
            (
                None,
                (f"auth.extraEnv[0].name={name}", "auth.extraEnv[0].value=example"),
                f"auth.extraEnv must not set {name}",
            )
            for name in ("LIVEKIT_JWT_PORT", "LIVEKIT_KEY_FILE", "LIVEKIT_KEY_FROM_FILE", "LIVEKIT_SECRET_FROM_FILE")
        ],
        (
            None,
            ("auth.livekitUrl=https://matrix.example.com/livekit/sfu",),
            "auth.livekitUrl must be a ws:// or wss:// URL",
        ),
        (None, ("livekit.extraConfig.keys.leaked=secret",), "livekit.extraConfig must not set keys;"),
        (None, ("livekit.extraConfig.rtc.node_ip=198.51.100.7",), "livekit.extraConfig must not set rtc.node_ip;"),
        (None, ("livekit.extraConfig.room.auto_create=true",), "livekit.extraConfig must not set room.auto_create;"),
        (
            None,
            ("livekit.extraConfig.rtc.port_range_start=50000", "livekit.extraConfig.rtc.port_range_end=60000"),
            "livekit.extraConfig must not set rtc.port_range_",
        ),
        (None, ("livekit.extraConfig.rtc=replaced",), "livekit.extraConfig.rtc must be a map"),
        (None, ("networkPolicy.enabled=true",), "networkPolicy.enabled requires networkPolicy.clientPodSelector"),
    ],
)
def test_invalid_values_fail_rendering(dropped: str | None, extra: tuple[str, ...], message: str) -> None:
    """Misconfigured calls fail at render time instead of producing a backend clients cannot use."""
    set_args = [arg for arg in REQUIRED if dropped is None or not arg.startswith(dropped)]
    completed = _run_helm_template(CHART, *set_args, *extra, release_name="matrixrtc")

    assert completed.returncode != 0
    assert message in completed.stderr
