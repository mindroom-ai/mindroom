{ config, lib, pkgs, ... }:

let
  cfg = config.services.mindroom-local-provisioning;
in
{
  options.services.mindroom-local-provisioning = {
    enable = lib.mkEnableOption "MindRoom local provisioning service";

    repoPath = lib.mkOption {
      type = lib.types.str;
      default = "/srv/mindroom";
      description = "Absolute path to a checkout of this repository.";
    };

    scriptPath = lib.mkOption {
      type = lib.types.str;
      default = "scripts/local_mindroom_provisioning_service.py";
      description = "Path to the provisioning script relative to repoPath.";
    };

    matrixHomeserver = lib.mkOption {
      type = lib.types.str;
      default = "https://mindroom.chat";
      description = "Matrix homeserver used for OpenID userinfo token verification and agent account registration.";
    };

    homeserverApiUrl = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional internal Matrix homeserver base URL for server-to-homeserver API calls; null uses matrixHomeserver.";
    };

    matrixServerName = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional Matrix server_name override when it differs from matrixHomeserver host.";
    };

    requiredRoom = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional local Matrix room ID (!...) or local room alias (#local:server) required for OpenID provisioning access.";
    };

    desktopPairingGrantsFile = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = ''
        Deprecated private JSON file of plain desktop pairing discovery grants; null disables this legacy input.
        Use a path outside home directories (hidden by ProtectHome) and the Nix store, such as
        /etc/mindroom-local-provisioning/desktop-pairing-grants.json.
        Ensure the mindroom-local-provisioning service user can read the file, for example with
        root:mindroom-local-provisioning ownership, mode 0640, and traversable parent directories.
      '';
    };

    matrixRegistrationTokenFile = lib.mkOption {
      type = lib.types.str;
      description = "File containing the Matrix registration token.";
    };

    approveUrl = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Chat UI page that approves device pairing links; null uses the service default (https://chat.mindroom.chat/connect).";
    };

    googleOAuthClientId = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Google desktop OAuth client ID distributed to paired local runtimes.";
    };

    googleOAuthClientSecretFile = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "File containing the Google desktop OAuth client secret distributed to paired local runtimes.";
    };

    listenHost = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "Bind address for the local provisioning HTTP server.";
    };

    listenPort = lib.mkOption {
      type = lib.types.port;
      default = 8776;
      description = "Bind port for the local provisioning HTTP server.";
    };

    corsOrigins = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ "https://chat.mindroom.chat" "capacitor://localhost" ];
      description = "CORS origins allowed to call provisioning endpoints from browser UI.";
    };

    forwardedAllowIps = lib.mkOption {
      type = lib.types.nullOr (lib.types.listOf lib.types.str);
      default = null;
      description = "Trusted reverse-proxy IPs or CIDRs whose X-Forwarded-For headers are honored; null uses the service default (127.0.0.1, ::1 or FORWARDED_ALLOW_IPS), and [ ] disables proxy header trust.";
    };

    statePath = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/mindroom-local-provisioning/state.sqlite3";
      description = "SQLite database path for pair sessions/connections; the first start imports a legacy .json file of the same name beside it, and a .json path opens the .sqlite3 database beside it.";
    };

    caddyHost = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional host name to publish through Caddy (for example provisioning.mindroom.chat).";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = (cfg.googleOAuthClientId == null) == (cfg.googleOAuthClientSecretFile == null);
        message = "googleOAuthClientId and googleOAuthClientSecretFile must be configured together.";
      }
    ];

    users.users.mindroom-local-provisioning = {
      isSystemUser = true;
      group = "mindroom-local-provisioning";
      home = "/var/lib/mindroom-local-provisioning";
    };
    users.groups.mindroom-local-provisioning = { };

    systemd.tmpfiles.rules = [
      "d /var/lib/mindroom-local-provisioning 0750 mindroom-local-provisioning mindroom-local-provisioning -"
    ];

    systemd.services.mindroom-local-provisioning = {
      description = "MindRoom Local Provisioning Service";
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      environment = {
        MATRIX_HOMESERVER = cfg.matrixHomeserver;
        MATRIX_REGISTRATION_TOKEN_FILE = cfg.matrixRegistrationTokenFile;
        MINDROOM_PROVISIONING_HOST = cfg.listenHost;
        MINDROOM_PROVISIONING_PORT = toString cfg.listenPort;
        MINDROOM_PROVISIONING_STATE_PATH = cfg.statePath;
        MINDROOM_PROVISIONING_CORS_ORIGINS = lib.concatStringsSep "," cfg.corsOrigins;
      } // lib.optionalAttrs (cfg.forwardedAllowIps != null) {
        MINDROOM_PROVISIONING_FORWARDED_ALLOW_IPS = lib.concatStringsSep "," cfg.forwardedAllowIps;
      } // lib.optionalAttrs (cfg.homeserverApiUrl != null) {
        MINDROOM_PROVISIONING_HOMESERVER_API_URL = cfg.homeserverApiUrl;
      } // lib.optionalAttrs (cfg.matrixServerName != null) {
        MATRIX_SERVER_NAME = cfg.matrixServerName;
      } // lib.optionalAttrs (cfg.requiredRoom != null) {
        MINDROOM_PROVISIONING_REQUIRED_ROOM = cfg.requiredRoom;
      } // lib.optionalAttrs (cfg.desktopPairingGrantsFile != null) {
        MINDROOM_PROVISIONING_DESKTOP_PAIRING_GRANTS_FILE = cfg.desktopPairingGrantsFile;
      } // lib.optionalAttrs (cfg.approveUrl != null) {
        MINDROOM_PROVISIONING_APPROVE_URL = cfg.approveUrl;
      } // lib.optionalAttrs (cfg.googleOAuthClientId != null) {
        MINDROOM_GOOGLE_OAUTH_CLIENT_ID = cfg.googleOAuthClientId;
        MINDROOM_GOOGLE_OAUTH_CLIENT_SECRET_FILE = cfg.googleOAuthClientSecretFile;
      };

      serviceConfig = {
        Type = "simple";
        User = "mindroom-local-provisioning";
        Group = "mindroom-local-provisioning";
        WorkingDirectory = cfg.repoPath;
        ExecStart = "${pkgs.uv}/bin/uv run --script ${cfg.repoPath}/${cfg.scriptPath}";
        Restart = "on-failure";
        RestartSec = "5s";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectHome = true;
        ProtectSystem = "strict";
        ReadWritePaths = [ "/var/lib/mindroom-local-provisioning" ];
      };
    };

    services.caddy.virtualHosts = lib.mkIf (cfg.caddyHost != null) {
      "${cfg.caddyHost}" = {
        extraConfig = ''
          reverse_proxy localhost:${toString cfg.listenPort}
        '';
      };
    };
  };
}
