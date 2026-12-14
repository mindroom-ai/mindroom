# Bridge Manager for Mindroom Instances

The `bridge.py` script provides a unified interface for managing Matrix bridges across Mindroom instances. It follows the same design patterns as `deploy.py` for consistency.

## Prerequisites

1. **Mindroom Instance with Matrix**: Create an instance with Matrix support first:
   ```bash
   ./deploy.py create my-instance --matrix tuwunel
   ./deploy.py start my-instance
   ```

2. **Bridge Credentials**: Obtain necessary credentials for each bridge type (see below)

## Quick Start

### Add a Telegram Bridge

```bash
# Add and configure Telegram bridge
./bridge.py add telegram --instance my-instance \
  --admin @you:m-my-instance.example.com \
  --api-id YOUR_API_ID \
  --api-hash YOUR_API_HASH \
  --bot-token YOUR_BOT_TOKEN

# Generate registration file
./bridge.py register telegram --instance my-instance

# For Tuwunel: Follow the manual registration steps shown
# For Synapse: Mount the generated registration file, then restart Matrix

# Start the bridge
./bridge.py start telegram --instance my-instance

# Check status
./bridge.py status --instance my-instance
```

## Commands

### `add` - Add and Configure a Bridge
```bash
./bridge.py add BRIDGE_TYPE [OPTIONS]
```
- **BRIDGE_TYPE**: `telegram`, `slack`, or `email`
- **Options**:
  - `--instance`: Target Mindroom instance (default: "default")
  - `--admin`: Matrix user ID granted bridge `admin` for Telegram and Slack (prompted when omitted); every other account gets the lowest level (`relaybot` for Telegram, `relay` for Slack)
  - Bridge-specific credentials (e.g., `--api-id`, `--bot-token`)

### `register` - Register with Matrix Server
```bash
./bridge.py register BRIDGE_TYPE --instance INSTANCE_NAME
```
Generates registration file and provides instructions for Matrix server registration.

### `start` - Start Bridge(s)
```bash
# Start specific bridge
./bridge.py start telegram --instance my-instance

# Start all bridges for instance
./bridge.py start --all --instance my-instance
```

Bridges created by older versions keep the permissions those versions generated, `user` for the whole homeserver domain and `admin` for `@admin:<domain>`, and anyone can register those accounts.
Fix such a bridge by hand: set `bridge.permissions` in its `data/config.yaml` to the lowest level for `*` (`relaybot` for Telegram, `relay` for Slack) plus `admin` for your own Matrix user ID, then restart it, or recreate it with `remove` and `add --admin`, which deletes its data.

### `stop` - Stop Bridge(s)
```bash
# Stop specific bridge
./bridge.py stop telegram --instance my-instance

# Stop all bridges
./bridge.py stop --all --instance my-instance
```

### `status` - Check Bridge Status
```bash
./bridge.py status --instance my-instance
```
Shows all bridges for an instance with their current status.

### `list` - List All Bridges
```bash
./bridge.py list
```
Shows all configured bridges across all instances.

### `logs` - View Bridge Logs
```bash
# View last 100 lines
./bridge.py logs telegram --instance my-instance

# Follow logs in real-time
./bridge.py logs telegram --instance my-instance --follow
```

### `remove` - Remove Bridge(s)
```bash
# Remove specific bridge
./bridge.py remove telegram --instance my-instance

# Remove all bridges for instance
./bridge.py remove --all --instance my-instance --force
```

## Bridge Types

### Telegram
**Required Credentials**:
- **API ID & Hash**: From https://my.telegram.org
- **Bot Token**: From @BotFather in Telegram

**Setup Steps**:
1. Create a bot with @BotFather
2. Get API credentials from my.telegram.org
3. Add bridge with credentials
4. Register and start

### Slack
**Required Credentials**:
- **App Token**: Socket Mode token (xapp-...) from Basic Information > App-Level Tokens
- **Bot Token**: Bot User OAuth Token (xoxb-...) from OAuth & Permissions
- **Team ID**: Workspace ID (T...) from your Slack URL or workspace settings

**Setup Steps**:
1. Create a new Slack App at https://api.slack.com/apps
2. Enable Socket Mode and generate an App-Level Token with connections:write scope
3. Add OAuth scopes: channels:history, channels:read, chat:write, users:read
4. Install app to your workspace
5. Get the Bot User OAuth Token
6. Find your Team ID in the Slack URL or workspace settings
7. Add bridge with credentials:
   ```bash
   ./bridge.py add slack --instance my-instance \
     --admin @you:m-my-instance.example.com \
     --app-token xapp-... \
     --bot-token xoxb-... \
     --team-id T...
   ```

### Email (Coming Soon)
**Required Credentials**:
- **Domain**: Your email domain
- **SMTP Settings**: Host, port, credentials

## Architecture

```
instance_data/
└── {instance_name}/
    ├── bridges/
    │   ├── telegram/
    │   │   ├── docker-compose.yml
    │   │   └── data/
    │   │       ├── config.yaml
    │   │       ├── registration.yaml
    │   │       └── mautrix-telegram.db
    │   ├── slack/
    │   └── email/
    └── ... (other instance data)
```

## Bridge Registration

### For Tuwunel/Conduit
[Grant your own Matrix account server admin](README.md#tuwunel-server-admins) first on a Compose Tuwunel instance.

1. The script generates `registration.yaml`.
2. Open the admin room `#admins:your-server.com` using an authorized admin account.
3. Send the command and the complete generated YAML together as **one message**, with the YAML inside triple backticks:

   ````text
   !admin appservices register
   ```
   <paste the complete registration.yaml contents here>
   ```
   ````

4. Check the response, then verify registration with `!admin appservices list`.

See the [Tuwunel appservice registration guide](https://github.com/matrix-construct/tuwunel/blob/main/docs/appservices.md#admin-room).

### For Synapse
1. The script adds registration to `homeserver.yaml`
2. The local Compose layout does not mount the generated registration file into the Synapse container
3. Manually expose the generated file at the configured `app_service_config_files` path
4. Restart Synapse for the selected instance: `./deploy.py restart my-instance --only-matrix`

## Port Allocation

Each bridge type has a default starting port:
- **Telegram**: 29317
- **Slack**: 29400
- **Email**: 29500

The allocator scans upward from that start, skipping ports reserved for the same bridge type across instances and ports currently in use on the host, up to port 30000.
These are starting points, not disjoint ranges.
Reservations for other bridge types are not checked, so a stopped bridge of another type can still hold the selected port in the registry.

## Docker Network

Generated bridge services join the external `<instance>_mindroom-network` and `mynetwork` networks.
`./bridge.py register <type> --instance <name>` creates either network when it is missing before generating the appservice registration.
Run registration before `./bridge.py start <type> --instance <name>` so both networks exist.

## Troubleshooting

### Bridge Won't Start
- Check logs: `./bridge.py logs telegram --instance my-instance`
- Verify registration: Check that bridge is registered with Matrix server
- Check ports: Ensure allocated port is not in use

### Registration Issues
- **Tuwunel**: Ensure you're in the admin room and have admin privileges
- **Synapse**: Check that `homeserver.yaml` has the correct registration path and that the generated file is mounted there

### Connection Issues
- Inspect the intended instance with `./deploy.py list`; confirm its Matrix container is running with `docker ps --filter label=com.docker.compose.project=my-instance`
- Check networks: `docker network inspect <instance>_mindroom-network` and `docker network inspect mynetwork`
- Ensure firewall allows bridge ports

## Integration with deploy.py

The bridge manager integrates seamlessly with Mindroom instances:

```bash
# Complete workflow
./deploy.py create demo --matrix tuwunel    # Create instance with Matrix
./deploy.py start demo                       # Start instance
./bridge.py add telegram --instance demo --admin @you:m-demo.example.com  # Add Telegram bridge
./bridge.py register telegram --instance demo # Register with Matrix
./bridge.py start telegram --instance demo   # Start bridge
```

## Data Persistence

- Bridge configurations are stored in the instance's data directory
- Registry tracked in `bridge_instances.json`
- Remove all bridges and their data for the selected instance with `./bridge.py remove --all --instance my-instance --force`

## Security Notes

- Never commit credential files or registration files
- Use environment variables for production deployments
- Regularly rotate bridge tokens and credentials
- Monitor bridge logs for security events
